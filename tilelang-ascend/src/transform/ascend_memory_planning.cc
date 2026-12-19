// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file ascend_memory_planning.cc
 * \brief Memory planning for Ascend NPU
 */

#include <algorithm>
#include <iostream>
#include <memory>
#include <queue>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arith/ir_mutator_with_analyzer.h"
#include "tir/analysis/var_use_def_analysis.h"
#include "tir/transforms/ir_utils.h"

#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>
#include <tvm/tir/utils.h>

#include "../op/ascend.h"
#include "../op/builtin.h"
#include "./common/ascend_ub_broadcast_fusion.h"
#include "./common/ascend_ub_decision.h"
#include "./common/ascend_ub_path.h"
#include "./common/ascend_ub_split.h"
#include "./common/attr.h"
#include "./common/collector.h"

#define ASCEND_SHARED_MEM_SIZE 196352
#define ASCEND_SHARED_DYN_MEM_SIZE 524032
#define ASCEND_WMMA_MATRIX_A_MEM_SIZE 65536
#define ASCEND_WMMA_MATRIX_B_MEM_SIZE 65536
#define ASCEND_WMMA_ACCUMULATOR_MEM_SIZE 131072

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;

static constexpr const char *kAscendMemoryPlanning =
    "tl.ascend_memory_planning";

TVM_REGISTER_PASS_CONFIG_OPTION(kAscendMemoryPlanning, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_strategy", String);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_path_steps", Integer);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_budget", Integer);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_loop_reuse", Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_live_range_split", Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_split_dma", Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_split_broadcast", Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_split_elementwise", Bool);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_fuse_broadcast_mul", String);
TVM_REGISTER_PASS_CONFIG_OPTION("tl.ascend_ub_rewrite_policy", String);

static size_t AlignUp(size_t value, size_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

class AscendMemoryPlanning : public arith::IRMutatorWithAnalyzer {
public:
  static PrimFunc Substitute(PrimFunc f, PassContext ctx) {
    bool auto_ascend_memory_planning =
        ctx->GetConfig<Bool>(kAscendMemoryPlanning, Bool(false)).value();

    using Addresses = Map<Var, PrimExpr>;
    using Shapes = Map<Var, Array<PrimExpr>>;
    auto external_address_map = f->GetAttr<Addresses>("address_map").value_or(Addresses{});
    auto shapes = [](const PrimFunc &func) {
      auto logical = func->GetAttr<Shapes>(kLogicBufferShapes);
      if (logical.defined()) return logical.value();
      return func->GetAttr<Shapes>("buffer_shapess").value_or(Shapes{});
    };

    String ub_strategy =
        ctx->GetConfig<String>("tl.ascend_ub_strategy", String("")).value();
    ICHECK(ub_strategy.empty() || ub_strategy == "reuse" || ub_strategy == "compact" ||
           ub_strategy == "inplace" || ub_strategy == "search")
        << "Unknown tl.ascend_ub_strategy: " << ub_strategy;
    bool auto_sync = ctx->GetConfig<Bool>("tl.ascend_auto_sync", Bool(false)).value();
    bool loop_reuse = ctx->GetConfig<Bool>("tl.ascend_ub_loop_reuse", Bool(false)).value();
    int64_t path_steps =
        ctx->GetConfig<Integer>("tl.ascend_ub_path_steps", Integer(0)).value()->value;
    ICHECK(path_steps >= 0 && path_steps <= 262144 &&
           (path_steps == 0 || ub_strategy == "search"))
        << "tl.ascend_ub_path_steps requires search and a budget in [0, 262144]";
    const int64_t budget =
        ctx->GetConfig<Integer>("tl.ascend_ub_budget", Integer(0)).value()->value;
    ICHECK(budget == 0 || (!ub_strategy.empty() && budget > 0 && budget % 32 == 0 &&
                           budget <= ASCEND_SHARED_MEM_SIZE))
        << "tl.ascend_ub_budget requires an explicit UB strategy and a positive "
           "32-byte multiple no larger than " << ASCEND_SHARED_MEM_SIZE;
    const int64_t limit = budget ? budget : ASCEND_SHARED_MEM_SIZE;
    // Keep the source planner alive while splitting the same original body.
    // TIR, proof and layout must always advance as one candidate.
    using Proof = AscendUBLiveRangeSplit::Proof;
    struct Candidate {
      PrimFunc func;
      std::shared_ptr<AscendMemoryPlanner> layout;
      String choice;
      int64_t bytes() const { return layout->UBBytes(); }
    };
    int plans = 0;
    auto plan = [&](const PrimFunc &func, const String &choice, Proof proof = {},
                    bool coalesce = false) {
      ++plans;
      return Candidate{func, std::make_shared<AscendMemoryPlanner>(
                                 func, external_address_map, shapes(func),
                                 auto_ascend_memory_planning, ub_strategy, auto_sync, path_steps,
                                 limit, loop_reuse, std::move(proof), coalesce),
                       choice};
    };
    const auto original = plan(f, "keep");
    auto selected = original;
    const bool rewrite = auto_sync && ub_strategy == "compact" && external_address_map.empty() &&
                         f->GetAttr<String>("npu_platform").value_or(String("")) == "M300" &&
                         IsAscendC(f);
    auto flag = [&](const char *key) { return ctx->GetConfig<Bool>(key, Bool(false)).value(); };
    const bool splitting = rewrite && flag("tl.ascend_ub_live_range_split");
    const bool dma = splitting && loop_reuse && flag("tl.ascend_ub_split_dma");
    const bool broadcasts = splitting && loop_reuse && flag("tl.ascend_ub_split_broadcast");
    const bool elementwise = splitting && flag("tl.ascend_ub_split_elementwise");
    auto fusion =
        ctx->GetConfig<String>("tl.ascend_ub_fuse_broadcast_mul", String("")).value();
    ICHECK(fusion.empty() || fusion == "axis0" || fusion == "axis1" || fusion == "both")
        << "Unknown tl.ascend_ub_fuse_broadcast_mul: " << fusion;
    auto policy = ctx->GetConfig<String>("tl.ascend_ub_rewrite_policy", String("")).value();
    ICHECK(policy.empty() || policy == "capacity" || policy == "balanced" || policy == "coalesce")
        << "Unknown tl.ascend_ub_rewrite_policy: " << policy;
    const bool controlled = rewrite && !policy.empty();
    if (controlled) {
      ICHECK(dma && flag("tl.ascend_ub_vector_broadcast") &&
             !broadcasts && !elementwise && fusion.empty())
          << "tl.ascend_ub_rewrite_policy requires loop reuse, live range and DMA splitting, "
             "vector broadcast, and no manual broadcast or elementwise rewrites";
    }
    auto split = [&](AscendUBLiveRangeSplit::Features features, const String &choice) {
      Proof proof;
      auto candidate = original.layout->SplitCandidate(original.func, proof, features);
      // A single definition can shorten a loop lifetime without renaming.
      if (candidate.same_as(original.func) && proof.broadcasts.empty()) return;
      auto alternative = plan(candidate, choice, std::move(proof));
      if (alternative.bytes() < selected.bytes()) selected = std::move(alternative);
    };
    auto fuse = [&](const Candidate &from, const String &mode) {
      auto fused = from.layout->FusionCandidate(from.func, mode);
      if (fused.same_as(from.func)) return from;
      auto alternative = plan(fused, mode, from.layout->GetProof());
      return alternative.bytes() <= from.bytes() ? alternative : from;
    };
    if (splitting) {
      split({}, "keep");
      if (dma) split({true, false, false}, "keep");
    }
    const auto base = selected;
    const int baseline_plans = plans;
    const bool pressure = base.bytes() > limit;
    const auto &work = base.layout->BroadcastWork();
    String reason = "fit";
    if (!controlled) {
      // Preserve the manual candidates, order and tie breaks.
      if (broadcasts) split({dma, true, false}, "broadcast");
      if (elementwise) split({false, false, true}, "elementwise");
      if (rewrite && !fusion.empty()) selected = fuse(selected, fusion);
    } else if (policy != "coalesce" && pressure) {
      reason = "pressure";
      split({dma, true, false}, "broadcast");
      split({false, false, true}, "elementwise");
      const auto best_split = selected;
      if (policy == "capacity") {
        selected = fuse(best_split, "both");
      } else if (selected.bytes() > limit) {
        selected = fuse(best_split, "axis0");
        if (selected.bytes() > limit) {
          // Always evaluate the all-axis fallback from the unfused body.
          auto both = fuse(best_split, "both");
          if (both.bytes() < selected.bytes()) selected = std::move(both);
        }
      }
    } else if (policy == "balanced" && work.Try()) {
      reason = "screen";
      split({dma, true, false}, "broadcast");
      selected = fuse(selected, "axis0");
      if (selected.choice != "axis0" || selected.bytes() >= base.bytes() ||
          !work.Confirm(selected.func)) {
        // An incomplete match must not silently commit the tentative split.
        selected = base;
        reason = "rollback";
      }
    }
    if (controlled &&
        (policy == "coalesce" || (policy == "balanced" && selected.bytes() > limit))) {
      if (policy == "coalesce") reason = "forced";
      if (M300CanCoalesce(base.func->body)) {
        auto candidate = plan(base.func, "coalesce", base.layout->GetProof(), true);
        if (candidate.bytes() < selected.bytes()) selected = std::move(candidate);
      }
    }
    f = selected.func;
    const auto &planner = *selected.layout;
    ICHECK_LE(planner.UBBytes(), limit)
        << "UB layout exceeds budget: " << planner.UBBytes() << " bytes, lower bound "
        << planner.UBLowerBound() << ", limit " << limit;
    auto fn_attr = f.CopyOnWrite()->attrs.CopyOnWrite();
    if (controlled) {
      fn_attr->dict.Set("tl.ascend_ub_base_bytes", Integer(base.bytes()));
      fn_attr->dict.Set("tl.ascend_ub_extra_plans", Integer(plans - baseline_plans));
      fn_attr->dict.Set("tl.ascend_ub_decision", selected.choice);
      fn_attr->dict.Set("tl.ascend_ub_reason", reason);
      fn_attr->dict.Set("tl.ascend_ub_merged", Integer(planner.MergedCount()));
    }
    // An explicit zero distinguishes a UB-free kernel from the legacy path.
    if (!ub_strategy.empty()) {
      fn_attr->dict.Set("tl.ascend_ub_bytes", Integer(planner.UBBytes()));
      fn_attr->dict.Set("tl.ascend_ub_live_bytes", Integer(planner.UBLiveBytes()));
      if (path_steps)
        fn_attr->dict.Set("tl.ascend_ub_path_iterations", Integer(planner.PathIterations()));
    }
    auto address_map = planner.GetAddressMap();
    auto buffer_sizes = planner.GetBufferSizes();

    Map<Var, PrimExpr> address_map_attr;
    for (const auto &kv : address_map) {
      Var buffer_var = GetRef<Var>(kv.first);
      address_map_attr.Set(buffer_var, Integer(kv.second));
    }
    fn_attr->dict.Set("address_map", address_map_attr);

    Map<Var, PrimExpr> size_map_attr;
    for (const auto &kv : buffer_sizes) {
      Var buffer_var = GetRef<Var>(kv.first);
      size_map_attr.Set(buffer_var, Integer(static_cast<int64_t>(kv.second)));
    }
    fn_attr->dict.Set("size_map", size_map_attr);
    return f;
  }

private:
  static bool IsAscendC(const PrimFunc &func) {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined()) return false;
    auto model = target.value()->GetAttr<String>("model").value_or(String(""));
    return model == "ascendc" || model == "auto";
  }

  class AscendMemoryPlanner : public StmtExprVisitor {
  public:
    explicit AscendMemoryPlanner(const PrimFunc &func,
                                 Map<Var, PrimExpr> external_address_map,
                                 Map<Var, Array<PrimExpr>> external_shape_map,
                                 bool auto_plan, String ub_strategy, bool auto_sync, int path_steps,
                                 int ub_budget, bool loop_reuse,
                                 AscendUBLiveRangeSplit::Proof proof, bool coalesce)
        : memory_auto_plan(auto_plan), ub_strategy_(ub_strategy), auto_sync_(auto_sync),
          path_steps_(path_steps), proof_(std::move(proof)) {
      bool m300 = func->GetAttr<String>("npu_platform").value_or(String("")) == "M300";
      strict_coalesce_ = coalesce;
      allow_inplace_ = (ub_strategy_ == "inplace" || coalesce) && m300;
      allow_loop_reuse_ = loop_reuse && auto_sync && m300 && !ub_strategy_.empty();
      retry_ub_ties_ = m300 && auto_plan && ub_strategy_.empty();
      // Preserve layouts needed by CalculateBufferSize.
      // PTO 4D shapes are [physical_M, physical_N, valid_M, valid_N].
      external_shape_map_ = external_shape_map;
      memory_limits_ = {{"shared.l1", ASCEND_SHARED_DYN_MEM_SIZE},
                        {"wmma.matrix_a", ASCEND_WMMA_MATRIX_A_MEM_SIZE},
                        {"wmma.matrix_b", ASCEND_WMMA_MATRIX_B_MEM_SIZE},
                        {"wmma.accumulator", ASCEND_WMMA_ACCUMULATOR_MEM_SIZE},
                        {"shared.ub", ub_budget}};

      SetPreAllocBuffer(external_address_map);
      SetTmpBuffers(external_shape_map);
      CollectPaddedOperands(func->body);

      operator()(func->body);
      PlanMemory();
    }

    const std::unordered_map<const VarNode *, int64_t> &GetAddressMap() const {
      return address_map_;
    }

    const std::unordered_map<const VarNode *, size_t> &GetBufferSizes() const {
      return buffer_sizes_;
    }

    int64_t UBBytes() const { return ub_bytes_; }
    int64_t UBLiveBytes() const { return ub_live_bytes_; }
    int64_t UBLowerBound() const { return ub_lower_bound_; }
    int MergedCount() const { return static_cast<int>(ub_successor_.size()); }
    const M300BroadcastWork &BroadcastWork() const { return work_; }
    int PathIterations() const { return path_iterations_; }

    const AscendUBLiveRangeSplit::Proof &GetProof() const { return proof_; }

    PrimFunc FusionCandidate(const PrimFunc &func, String mode) const {
      auto operand = [this](const PrimExpr &arg, int64_t n, int mask) {
        return FullUBOperand(arg, n, mask);
      };
      auto flat = [this](const ForNode *loop) { return IsFlatLoop(loop); };
      return AscendUBBroadcastFusion(operand, flat, std::move(mode)).Rewrite(func);
    }

    PrimFunc SplitCandidate(const PrimFunc &func, AscendUBLiveRangeSplit::Proof &proof,
                            AscendUBLiveRangeSplit::Features features) const {
      auto operand = [this, features](const PrimExpr &arg, int64_t n, int mask) {
        return FullUBOperand(arg, n, mask, !features.dma);
      };
      auto flat = [this](const ForNode *loop) { return IsFlatLoop(loop); };
      return AscendUBLiveRangeSplit(operand, flat).Rewrite(func, proof, features);
    }

  private:
    struct StorageEntry {
      uint64_t const_nbits{0};
      std::vector<std::vector<const VarNode *>> allocs;
    };

    struct StmtEntry {
      const Object *stmt{};
      int64_t scope_pair_offset{0};
      std::vector<const VarNode *> touched;
    };

    struct EventEntry {
      std::vector<const VarNode *> gen;
      std::vector<const VarNode *> kill;
    };

    struct AllocEntry {
      size_t level{0};
      const AllocateNode *alloc{nullptr};
    };

    struct StmtAttr {
      size_t level{0};
    };

    // Track a buffer touch for NPU shared memory.
    void TrackBufferTouch(const VarNode *buf) {
      if (auto view = ub_views_.find(buf); view != ub_views_.end())
        buf = view->second;
      auto it = alloc_info_.find(buf);
      if (it != alloc_info_.end() && it->second.alloc) {
        if (!ub_strategy_.empty() && buffer_scopes_.count(buf) &&
            buffer_scopes_.at(buf) == "shared.ub") {
          auto &use = ub_lifetimes_.try_emplace(buf, UBUse{ub_phase_, ub_phase_}).first->second;
          use.end = ub_phase_;
          // Only the first access in an iteration can kill a carried value.
          if (in_flat_loop_)
            loop_first_write_.try_emplace(buf, buf == loop_overwrite_);
          // A subsequent access disqualifies the proposed last read.
          if (allow_inplace_)
            ub_successor_.erase(buf);
          return;
        }
        if (IsNPUSharedMemory(GetRef<Var>(buf))) {
          scope_.back().touched.push_back(buf);

          if (first_use_.count(buf) == 0) {
            first_use_[buf] = linear_seq_.size();
            DLOG(DEBUG) << "First use of buffer " << buf->name_hint
                        << " at statement index " << linear_seq_.size();
          }
        }
      }
    }

    void VisitStmt_(const AllocateNode *op) final {
      size_t level = scope_.size();
      const VarNode *buf = op->buffer_var.get();

      alloc_info_[buf].alloc = op;
      alloc_info_[buf].level = level;

      if (IsNPUSharedMemory(op->buffer_var)) {
        ICHECK(buffer_names_.find(buf->name_hint) == buffer_names_.end())
            << "Duplicate buffer name found: " << buf->name_hint
            << ". Please ensure all buffers have unique names.";
        buffer_names_.insert(buf->name_hint);

        std::string scope = GetPtrStorageScope(op->buffer_var);
        if (memory_limits_.count(scope)) {
          buffer_scopes_[buf] = scope;
          origin_buffer.push_back(buf);
          buffer_sizes_[buf] = CalculateBufferSize(op);

          DLOG(DEBUG) << "Found NPU memory allocation: "
                      << op->buffer_var->name_hint << " scope=" << scope
                      << " size=" << buffer_sizes_[buf] << " bytes";
        }
      }

      StmtExprVisitor::VisitStmt_(op);
    }

    void VisitStmt_(const BufferStoreNode *op) final {
      scope_.push_back(StmtEntry());
      StmtExprVisitor::VisitStmt_(op);

      TrackBufferTouch(op->buffer->data.get());
      if (auto_sync_ && !ub_strategy_.empty() && !ub_control_depth_)
        ++ub_phase_;

      StmtEntry e = scope_.back();
      scope_.pop_back();
      if (!e.touched.empty()) {
        e.stmt = op;
        UpdateStmtAttr(op, scope_level_);
        linear_seq_.push_back(e);
      }
    }

    // Check both the logical element count and the physical extent. The
    // in-place rules require FP32. Loop overwrites can also be narrow casts.
    const VarNode *FullUBOperand(const PrimExpr &expr, int64_t count, int mask,
                                 bool fp32 = true) const {
      const auto *ptr = expr.as<CallNode>();
      if (!ptr || !ptr->op.same_as(builtin::tvm_access_ptr()) || ptr->args.size() != 5)
        return nullptr;
      const auto *buf = ptr->args[1].as<VarNode>();
      const auto *extent = ptr->args[3].as<IntImmNode>();
      const auto *access = ptr->args[4].as<IntImmNode>();
      if (!buf || !extent || !access || extent->value != count || access->value != mask ||
          !is_zero(ptr->args[2]) ||
          !buffer_scopes_.count(buf) || buffer_scopes_.at(buf) != "shared.ub" ||
          pre_alloc_buffer_.count(buf->name_hint) || ub_views_.count(buf))
        return nullptr;
      const auto *alloc = alloc_info_.at(buf).alloc;
      DataType dtype = alloc->dtype;
      if (dtype != ptr->args[0].dtype() ||
          (dtype != DataType::Float(32) &&
           (fp32 || (dtype != DataType::Float(16) && dtype != DataType::Int(8)))) ||
          alloc->ConstantAllocationSize() != count ||
          buffer_sizes_.at(buf) != static_cast<size_t>(count) * dtype.bytes())
        return nullptr;
      return buf;
    }

    // A write bit alone is insufficient: a strided or masked instruction
    // can preserve part of the previous iteration. Accept dense count forms
    // whose destination does not also appear among their inputs.
    const VarNode *LoopOverwrite(const CallNode *call) const {
      // Only the internal candidate carries these identities. Every use
      // of such a tile was proved to be a full GM load or a Cast read.
      if (!proof_.dma.empty() && call->op.same_as(builtin::call_extern()) &&
          call->args.size() == 9) {
        const auto *ptr = call->args[2].as<CallNode>();
        if (ptr && ptr->op.same_as(builtin::tvm_access_ptr()) && ptr->args.size() == 5) {
          const auto *dst = ptr->args[1].as<VarNode>();
          if (proof_.dma.count(dst)) return dst;
        }
      }
      if (!proof_.broadcasts.empty() && call->op.same_as(ascend_broadcast()) &&
          call->args.size() == 9) {
        const auto *ptr = UBTypedPointer(call->args[1]);
        const auto *dst = ptr ? ptr->args[1].as<VarNode>() : nullptr;
        if (proof_.broadcasts.count(dst)) return dst;
      }
      if (call->op.same_as(ascend_m300_broadcast_mul()) && call->args.size() == 6) {
        const int64_t rows = DenseUBBroadcast::Number(call->args[4]);
        const int64_t cols = DenseUBBroadcast::Number(call->args[5]);
        if (rows <= 1 || cols <= 1 || rows > ASCEND_SHARED_MEM_SIZE / 4 / cols) return nullptr;
        const auto *dst = FullUBOperand(call->args[0], rows * cols, 2);
        if (!dst) return nullptr;
        for (size_t i = 1; i < call->args.size(); ++i)
          if (UsesVar(call->args[i], [dst](const VarNode *v) { return v == dst; })) return nullptr;
        return dst;
      }
      size_t dst_index = 0;
      if (call->op.same_as(ascend_clamp()) && call->args.size() == 6)
        dst_index = 1;
      else if (!(call->op.same_as(ascend_round()) && call->args.size() == 3) &&
               !(call->args.size() == 4 &&
                 (call->op.same_as(ascend_cast()) || call->op.same_as(ascend_mul()) ||
                  call->op.same_as(ascend_add()) || call->op.same_as(ascend_div()))))
        return nullptr;
      const auto *count = call->args.back().as<IntImmNode>();
      if (!count || count->value <= 0)
        return nullptr;
      const auto *dst = FullUBOperand(call->args[dst_index], count->value, 2, false);
      if (!dst)
        return nullptr;
      for (size_t i = 0; i < call->args.size(); ++i) {
        if (i != dst_index && UsesVar(call->args[i], [dst](const VarNode *v) { return v == dst; }))
          return nullptr;
      }
      return dst;
    }

    using UBPair = std::pair<const VarNode *, const VarNode *>;
    UBPair InplaceCandidate(const CallNode *call) const {
      if (strict_coalesce_) {
        if (!after_full_barrier_) return {};
        auto full = [this](const PrimExpr &arg, int64_t n, int mask) {
          return FullUBOperand(arg, n, mask);
        };
        auto pair = M300LastUse(call, external_shape_map_, full);
        if (!pair.first || !ub_lifetimes_.count(pair.first) ||
            ub_lifetimes_.count(pair.second) || ub_lifetimes_.at(pair.first).end == ub_phase_)
          return {};
        return pair;
      }
      if (!call || call->args.size() != 4 ||
          !(call->op.same_as(ascend_add()) || call->op.same_as(ascend_div())))
        return {};
      const auto *count = call->args[3].as<IntImmNode>();
      if (!count || count->value <= 0)
        return {};
      const auto *dst = FullUBOperand(call->args[0], count->value, 2);
      const auto *lhs = FullUBOperand(call->args[1], count->value, 1);
      const auto *rhs = FullUBOperand(call->args[2], count->value, 1);
      if (!dst || !lhs || !rhs || lhs == rhs || dst == lhs || dst == rhs ||
          ub_lifetimes_.count(dst) || !ub_lifetimes_.count(lhs))
        return {};
      // Other asynchronous readers of lhs must have drained before a write.
      if (ub_lifetimes_.at(lhs).end == ub_phase_)
        return {};
      return {lhs, dst};
    }

    // ReinterpretCast returns a view, not a copy. Resolve chained views to
    // their original allocation so later reads keep the storage alive and
    // automatic synchronization sees the same address for every view.
    void BindUBView(const CallNode *call) {
      ICHECK_EQ(call->args.size(), 3U) << "Malformed UB reinterpretcast";
      auto operand = [&](size_t i) {
        const auto *ptr = call->args[i].as<CallNode>();
        ICHECK(ptr && ptr->op.same_as(builtin::tvm_access_ptr()) && ptr->args.size() == 5 &&
               is_zero(ptr->args[2])) << "Expected a base UB pointer for reinterpretcast";
        const auto *var = ptr->args[1].as<VarNode>();
        ICHECK(var && buffer_scopes_.count(var) && buffer_scopes_.at(var) == "shared.ub")
            << "Expected an allocated UB buffer for reinterpretcast";
        return var;
      };
      const auto *dst = operand(0);
      const auto *src = operand(1);
      const auto *root = ub_views_.count(src) ? ub_views_.at(src) : src;
      // Unrolling can repeat the same binding. Changing its backing
      // allocation would require tracking multiple disjoint live ranges.
      bool same_view = ub_views_.count(dst) && ub_views_.at(dst) == root;
      ICHECK(dst != src && (same_view || (!ub_views_.count(dst) && !ub_lifetimes_.count(dst) &&
                                         !first_use_.count(dst))) &&
             !pre_alloc_buffer_.count(dst->name_hint))
          << "UB reinterpretcast needs a fresh view without a fixed address";
      // Padding to 32 bytes must not enlarge the logical tensor available
      // to ReinterpretCast, even when both aligned allocations are equal.
      auto bits = [&](const VarNode *var) {
        auto alloc = alloc_info_.at(var).alloc;
        return alloc->ConstantAllocationSize() * alloc->dtype.bits() * alloc->dtype.lanes();
      };
      ICHECK(bits(dst) <= bits(src) && buffer_sizes_.at(dst) <= buffer_sizes_.at(src))
          << "UB reinterpretcast view exceeds its source";
      ub_views_[dst] = root;
    }

    void VisitStmt_(const EvaluateNode *op) final {
      const auto *call = op->value.as<CallNode>();
      if (call && call->op.same_as(ascend_reinterpretcast()))
        BindUBView(call);
      if (call && call->op.same_as(ascend_broadcast())) work_.Observe(call, flat_trips_);
      UBPair candidate{};
      if (in_flat_loop_)
        loop_overwrite_ = LoopOverwrite(call);
      if (allow_inplace_ && !ub_control_depth_ && !in_flat_loop_)
        candidate = InplaceCandidate(call);
      if (strict_coalesce_) {
        after_full_barrier_ = call && call->op.same_as(ascend_pipe_barrier()) &&
                              call->args.size() == 1 && call->args[0].as<StringImmNode>() &&
                              call->args[0].as<StringImmNode>()->value == "ALL";
      }
      scope_.push_back(StmtEntry());
      StmtExprVisitor::VisitStmt_(op);
      if (candidate.first)
        ub_successor_[candidate.first] = candidate.second;

      // AscendSyncInsert orders overlapping physical ranges when enabled.
      // With manual sync, even a textually dead tile may still be in flight.
      if (!ub_strategy_.empty() && !ub_control_depth_) {
        if (auto_sync_ || (call && call->op.same_as(ascend_pipe_barrier()) &&
                           call->args.size() == 1 && call->args[0].as<StringImmNode>() &&
                           call->args[0].as<StringImmNode>()->value == "ALL"))
          ++ub_phase_;
      }

      StmtEntry e = scope_.back();
      scope_.pop_back();
      if (!e.touched.empty()) {
        e.stmt = op;
        UpdateStmtAttr(op, scope_level_);
        linear_seq_.push_back(e);
      }
    }

    void VisitExpr_(const BufferLoadNode *op) final {
      StmtExprVisitor::VisitExpr_(op);
      TrackBufferTouch(op->buffer->data.get());
    }

    void VisitExpr_(const VarNode *buf) final { TrackBufferTouch(buf); }

    void VisitExpr_(const CallNode *op) final {
      if (op->op.same_as(builtin::tvm_access_ptr())) {
        Var buffer = Downcast<Var>(op->args[1]);
        if (IsNPUSharedMemory(buffer)) {
          TrackBufferTouch(buffer.get());
        }
      }
      StmtExprVisitor::VisitExpr_(op);
    }

    // Cal Scope level and save linear stmt event
    template <typename T> void VisitNewScope(const T *op, bool atomic_region = false) {
      scope_.push_back(StmtEntry());
      StmtEntry e;
      e.stmt = op;
      UpdateStmtAttr(op, scope_level_);
      int64_t begin_index = static_cast<int64_t>(linear_seq_.size());

      linear_seq_.push_back(e);
      // A barrier on a conditional path or in a zero-trip loop may not run.
      // Keep the entire region in one phase, including loop-carried values.
      // A pointer let can also extend a buffer's use through an alias.
      ub_control_depth_ += atomic_region;
      StmtExprVisitor::VisitStmt_(op);
      ub_control_depth_ -= atomic_region;

      e.touched = std::move(scope_.back().touched);
      scope_.pop_back();
      int64_t end_index = static_cast<int64_t>(linear_seq_.size());

      e.scope_pair_offset = begin_index - end_index;
      linear_seq_.push_back(e);
      linear_seq_[begin_index].scope_pair_offset = end_index - begin_index;
    }

    void VisitStmt_(const AttrStmtNode *op) final { VisitNewScope(op); }
    void VisitStmt_(const IfThenElseNode *op) final { VisitNewScope(op, true); }

    bool IsFlatLoop(const ForNode *op) const {
      const auto *extent = op->extent.as<IntImmNode>();
      const auto *body = op->body.as<SeqStmtNode>();
      if (!allow_loop_reuse_ || ub_control_depth_ || !ub_views_.empty() ||
          op->kind != ForKind::kSerial || !op->min.as<IntImmNode>() ||
          !extent || extent->value <= 0 || !body || body->seq.empty())
        return false;
      for (const Stmt &stmt : body->seq) {
        const auto *eval = stmt.as<EvaluateNode>();
        const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
        if (!call || call->op.same_as(ascend_reinterpretcast()))
          return false;
      }
      return true;
    }

    void VisitStmt_(const ForNode *op) final {
      scope_level_++;
      if (IsFlatLoop(op)) {
        // AscendSyncInsert handles physical overlaps across the back edge.
        // A temporary fully defined before any read has the same live range
        // on every iteration. Pin all other operands over the whole loop.
        const int64_t begin = ub_phase_;
        in_flat_loop_ = true;
        flat_trips_ = op->extent.as<IntImmNode>()->value;
        VisitNewScope(op);
        flat_trips_ = 0;
        in_flat_loop_ = false;
        loop_overwrite_ = nullptr;
        for (const auto &[buf, overwritten] : loop_first_write_) {
          if (!overwritten) {
            auto &use = ub_lifetimes_.at(buf);
            use.start = std::min(use.start, begin);
            use.end = ub_phase_ - 1;
          }
        }
        loop_first_write_.clear();
      } else {
        VisitNewScope(op, true);
      }
      scope_level_--;
    }
    void VisitStmt_(const WhileNode *op) final { VisitNewScope(op, true); }
    void VisitStmt_(const AssertStmtNode *op) final { VisitNewScope(op); }
    void VisitStmt_(const LetStmtNode *op) final {
      VisitNewScope(op, op->var.dtype().is_handle());
    }

    void SetPreAllocBuffer(Map<Var, PrimExpr> external_address_map) {
      for (const auto &kv : external_address_map) {
        const VarNode *buf = kv.first.get();
        const auto *address = kv.second.as<IntImmNode>();
        ICHECK(address) << "Expected a constant address for " << buf->name_hint;
        int64_t addr_offset = address->value;
        if (pre_alloc_buffer_.count(buf->name_hint)) {
          LOG(FATAL) << "Buffer " << buf->name_hint
                     << " already been allocated.";
        }
        pre_alloc_buffer_[buf->name_hint] = addr_offset;
      }
    }

    void SetTmpBuffers(Map<Var, Array<PrimExpr>> external_shape_map) {
      for (auto &kv : external_shape_map) {
        const VarNode *buf = kv.first.get();
        std::string scope = GetPtrStorageScope(kv.first);
        if (!pre_alloc_buffer_.count(buf->name_hint) && scope == "shared.ub") {
          tmp_buffers.push_back(buf);
        }
      }
    }

    void PlanMemory() {
      LivenessAnalysis();
      CollectLoopInfo();

      std::unordered_map<std::string, std::vector<const VarNode *>>
          scope_groups;
      // Preserve declaration order for simultaneous first uses. Iterating
      // buffer_scopes_ here made even feasibility depend on Var addresses.
      for (const VarNode *buffer : origin_buffer) {
        if (!ub_views_.count(buffer))
          scope_groups[buffer_scopes_.at(buffer)].push_back(buffer);
      }

      DLOG(DEBUG) << "Memory planning by scope groups:";
      for (const auto &kv : scope_groups) {
        DLOG(DEBUG) << "  Scope " << kv.first << ": " << kv.second.size()
                    << " buffers";
      }

      for (const auto &scope_kv : scope_groups) {
        if (scope_kv.first == "shared.ub" && !ub_strategy_.empty())
          PlanUB();
        else if (memory_auto_plan)
          PlanMemoryForScope(scope_kv.first, scope_kv.second);
        else
          PlanMemoryForScopeLinear(scope_kv.first, scope_kv.second);
      }
      for (const auto &view : ub_views_)
        address_map_[view.first] = address_map_.at(view.second);
    }

    void LivenessAnalysis() {
      std::unordered_set<const VarNode *> touched;
      for (size_t i = linear_seq_.size(); i != 0; --i) {
        const StmtEntry &s = linear_seq_[i - 1];
        for (const VarNode *buffer : s.touched) {
          if (!touched.count(buffer)) {
            touched.insert(buffer);
            event_map_[s.stmt].kill.push_back(buffer);
          }
        }
      }

      for (size_t i = 0; i < linear_seq_.size(); ++i) {
        const StmtEntry &s = linear_seq_[i];
        for (const VarNode *buffer : s.touched) {
          if (first_use_.count(buffer) && first_use_[buffer] == i) {
            event_map_[s.stmt].gen.push_back(buffer);
          }
        }
      }

      ReorderKillPoints();

      DLOG(DEBUG) << "Liveness Analysis Results:";
      for (const auto &event_pair : event_map_) {
        const EventEntry &entry = event_pair.second;
        if (entry.gen.empty() && entry.kill.empty())
          continue;

        std::stringstream gen_ss, kill_ss;
        for (const VarNode *var : entry.gen)
          gen_ss << var->name_hint << " ";
        for (const VarNode *var : entry.kill)
          kill_ss << var->name_hint << " ";

        DLOG(DEBUG) << "  Statement: " << event_pair.first->GetTypeKey();
        if (!entry.gen.empty())
          DLOG(DEBUG) << "    GEN: " << gen_ss.str();
        if (!entry.kill.empty())
          DLOG(DEBUG) << "    KILL: " << kill_ss.str();
      }
    }

    void ReorderKillPoints() {
      std::vector<StmtEntry> gen_kill_seq;
      for (const auto &stmt_entry : linear_seq_) {
        if (!event_map_[stmt_entry.stmt].gen.empty() ||
            !event_map_[stmt_entry.stmt].kill.empty()) {
          gen_kill_seq.push_back(stmt_entry);
        }
      }

      for (auto &event_pair : event_map_) {
        const Object *stmt = event_pair.first;
        EventEntry &event = event_pair.second;

        if (event.kill.empty())
          continue;

        ICHECK(stmt_attrs_.count(stmt));
        int kill_level = stmt_attrs_.at(stmt).level;

        std::unordered_set<const VarNode *> visited_buffers;

        for (auto it = event.kill.begin(); it != event.kill.end();) {
          const VarNode *buffer = *it;
          bool found_gen = false;
          int gen_level = 0;

          for (const auto &gen_pair : event_map_) {
            const auto &gen_event = gen_pair.second;
            if (std::find(gen_event.gen.begin(), gen_event.gen.end(), buffer) !=
                gen_event.gen.end()) {
              found_gen = true;
              gen_level = stmt_attrs_.at(gen_pair.first).level;
              break;
            }
          }

          if (found_gen && kill_level > gen_level) {
            if (visited_buffers.count(buffer)) {
              ++it;
              continue;
            }

            it = event.kill.erase(it);

            const Object *last_stmt_at_level = nullptr;
            auto stmt_it = gen_kill_seq.begin();
            for (; stmt_it != gen_kill_seq.end(); ++stmt_it) {
              if (stmt_it->stmt == stmt) {
                break;
              }
            }

            for (; stmt_it != gen_kill_seq.end(); ++stmt_it) {
              auto next_it = stmt_it + 1;
              if (next_it == gen_kill_seq.end() ||
                  stmt_attrs_.at(next_it->stmt).level == gen_level - 1) {
                last_stmt_at_level = stmt_it->stmt;
                break;
              }
            }

            if (last_stmt_at_level) {
              event_map_[last_stmt_at_level].kill.push_back(buffer);
              visited_buffers.insert(buffer);
            }
          } else {
            ++it;
          }
        }
      }
    }

    int64_t FindEventIndex(const VarNode *buffer, bool use_gen) {
      for (const auto &event_pair : event_map_) {
        const EventEntry &event = event_pair.second;
        const auto &vec = use_gen ? event.gen : event.kill;
        auto it = std::find(vec.begin(), vec.end(), buffer);
        if (it != vec.end()) {
          for (size_t i = 0; i < linear_seq_.size(); ++i) {
            if (linear_seq_[i].stmt == event_pair.first) {
              return static_cast<int64_t>(i);
            }
          }
          break;
        }
      }
      return -1;
    }

    /*!
     * \brief Collect loop intervals and buffer touch indices for
     *        loop-aware liveness extension.
     *
     * After LivenessAnalysis, the KILL point of a buffer is set to its
     * last touch in the linearized IR.  However, when a buffer is
     * defined *before* a loop and touched *inside* the loop body, it
     * is actually live across every iteration — its real KILL should
     * be the loop's end, not the textual last touch inside the body.
     *
     * This method pre-computes:
     *   1. loop_intervals_  — [begin, end] index pairs for every
     *      ForNode / WhileNode in linear_seq_.
     *   2. buffer_touch_indices_ — for every buffer, a sorted set of
     *      all linear_seq_ indices where it is touched.
     */
    void CollectLoopInfo() {
      for (size_t i = 0; i < linear_seq_.size(); ++i) {
        const StmtEntry &s = linear_seq_[i];
        if (s.scope_pair_offset > 0 && s.stmt &&
            (s.stmt->IsInstance<ForNode>() ||
             s.stmt->IsInstance<WhileNode>())) {
          int64_t begin = static_cast<int64_t>(i);
          int64_t end = begin + s.scope_pair_offset;
          loop_intervals_.push_back({begin, end});
        }
      }

      for (size_t i = 0; i < linear_seq_.size(); ++i) {
        for (const VarNode *buf : linear_seq_[i].touched) {
          buffer_touch_indices_[buf].insert(static_cast<int64_t>(i));
        }
      }
    }

    /*!
     * \brief Extend a buffer's KILL index to cover loops in which it
     *        is live across iterations.
     *
     * The linearized IR represents a loop body as a single pass, so the
     * liveness analysis computes a buffer's KILL as the last touch
     * *within one iteration*.  However, when a buffer is defined
     * *before* a loop and touched *inside* the loop body, it is
     * actually live across every iteration — its real KILL should be
     * the loop's end, not the textual last touch inside the body.
     *
     * This handles the case where a buffer (e.g. index_ub) is
     * initialized once before a segment loop and read in every
     * iteration.  Without this extension, the planner may reuse the
     * buffer's memory for another buffer (e.g. merged_ub) that is
     * written inside the same loop, causing silent data corruption.
     *
     * For each loop [loop_begin, loop_end] where:
     *   - GEN < loop_begin  (buffer defined before the loop)
     *   - loop_begin <= KILL < loop_end  (buffer's last touch is inside)
     * the KILL is extended to loop_end.  This applies to all enclosing
     * loops, so we take the maximum loop_end.
     */
    int64_t ExtendKillIndex(const VarNode *buffer, int64_t gen_idx,
                            int64_t kill_idx) {
      if (kill_idx < 0) {
        return kill_idx;
      }
      auto it = buffer_touch_indices_.find(buffer);
      if (it == buffer_touch_indices_.end()) {
        return kill_idx;
      }
      const std::set<int64_t> &touches = it->second;

      int64_t extended = kill_idx;
      for (const auto &loop : loop_intervals_) {
        int64_t loop_begin = loop.first;
        int64_t loop_end = loop.second;

        if (gen_idx < loop_begin && kill_idx >= loop_begin &&
            kill_idx < loop_end) {
          auto touch_it = touches.upper_bound(loop_begin);
          if (touch_it != touches.end() && *touch_it < loop_end) {
            extended = std::max(extended, loop_end);
          }
        }
      }
      return extended;
    }

    void PlanMemoryForScope(const std::string &scope,
                            const std::vector<const VarNode *> &buffers) {
      DLOG(DEBUG) << "Planning memory for scope: " << scope;

      std::vector<LiveInterval> intervals;
      std::unordered_map<const VarNode *, int64_t> pre_alloc_scope_buffer;
      for (const VarNode *buffer : buffers) {
        if (pre_alloc_buffer_.count(buffer->name_hint) > 0) {
          pre_alloc_scope_buffer[buffer] = pre_alloc_buffer_[buffer->name_hint];
        };

        int64_t start = FindEventIndex(buffer, true);
        int64_t end = FindEventIndex(buffer, false);

        if (start != -1 && end != -1) {
          end = ExtendKillIndex(buffer, start, end);
          intervals.emplace_back(buffer, start, end, buffer_sizes_[buffer]);
          DLOG(DEBUG) << "Buffer " << buffer->name_hint << ": [" << start
                      << ", " << end << "], size=" << buffer_sizes_[buffer];
        }
      }

      std::stable_sort(intervals.begin(), intervals.end(),
                       [](const LiveInterval &a, const LiveInterval &b) {
                         return a.start < b.start;
                       });

      // Keep every successful declaration-order layout. When a group of
      // simultaneous first uses strands a hole, one alternative is to put
      // smaller buffers first, leaving a larger block adjacent to the tail.
      // Do not retry fixed placements or change the order of distinct starts.
      auto smaller_first = [](const LiveInterval &a, const LiveInterval &b) {
        return a.start == b.start ? a.size < b.size : a.start < b.start;
      };
      bool retry = retry_ub_ties_ && scope == "shared.ub" &&
                   pre_alloc_scope_buffer.empty() &&
                   !std::is_sorted(intervals.begin(), intervals.end(), smaller_first);
      auto run = [&](bool may_retry) {
        LinearScanAllocator allocator(memory_limits_[scope],
                                      pre_alloc_scope_buffer);
        return allocator.allocate(intervals, may_retry);
      };
      auto allocations = run(retry);
      if (retry && allocations.empty()) {
        std::stable_sort(intervals.begin(), intervals.end(), smaller_first);
        allocations = run(false);
      }

      for (const auto &alloc : allocations) {
        address_map_[alloc.buffer] = alloc.offset;
        DLOG(DEBUG) << "Allocated buffer " << alloc.buffer->name_hint
                    << " at offset " << alloc.offset << " (size=" << alloc.size
                    << ")";
      }

      size_t total_used = 0;
      for (const auto &alloc : allocations) {
        total_used = std::max(total_used, alloc.offset + alloc.size);
      }

      DLOG(DEBUG) << "Scope " << scope << " memory usage: " << total_used << "/"
                  << memory_limits_[scope] << " bytes ("
                  << (total_used * 100.0 / memory_limits_[scope]) << "%)";
      if (total_used > memory_limits_[scope]) {
        DLOG(WARNING) << "Memory limit exceeded for scope " << scope << ": "
                      << total_used << " > " << memory_limits_[scope];
      }
    }

    void PlanMemoryForScopeLinear(const std::string &scope,
                                  const std::vector<const VarNode *> &buffers) {
      bool check_overflow = false; // reserve memory overflow check
      int64_t current_offset = 0;
      int64_t max_offset = 0;

      // Allocate origin buffer first, then tmp buffer in shared memory
      auto alloc_buffer = [&](const VarNode *buffer, int64_t &offset,
                              const std::string &err_prefix) -> bool {
        int64_t buf_size = buffer_sizes_[buffer];
        if (offset + buf_size > memory_limits_[scope] && check_overflow) {
          LOG(FATAL) << err_prefix << " Out of memory in scope: " << scope
                     << "\nBuffer: " << buffer->name_hint
                     << "\nRequired size: " << buf_size
                     << "\nCurrent offset: " << offset
                     << "\nMemory limit: " << memory_limits_[scope];
          return false;
        }
        address_map_[buffer] = offset;
        offset = static_cast<int64_t>(AlignUp(offset + buf_size, 32));
        return true;
      };

      for (const VarNode *buffer : origin_buffer) {
        if (std::find(buffers.begin(), buffers.end(), buffer) ==
            buffers.end()) {
          continue;
        }
        if (pre_alloc_buffer_.count(buffer->name_hint)) {
          address_map_[buffer] = pre_alloc_buffer_[buffer->name_hint];
          max_offset = std::max(
              max_offset,
              static_cast<int64_t>(pre_alloc_buffer_[buffer->name_hint] +
                                   buffer_sizes_[buffer]));
        } else if (scope != "shared.ub") {
          alloc_buffer(buffer, current_offset,
                       "Linear memory allocation failed!");
          max_offset = std::max(max_offset, current_offset);
        }
      }
      // Allocate tmp buffer/default buffer after origin buffer to avoid
      // fragmention in shared memory
      if (scope == "shared.ub") {
        for (const VarNode *buffer : origin_buffer) {
          if (std::find(tmp_buffers.begin(), tmp_buffers.end(), buffer) !=
                  tmp_buffers.end() &&
              !address_map_.count(buffer) && !ub_views_.count(buffer)) {
            alloc_buffer(buffer, max_offset,
                         "Linear tmp memory allocation failed!");
          }
        }
      }
    }

    struct LiveInterval {
      const VarNode *buffer;
      int64_t start;
      int64_t end;
      size_t size;

      LiveInterval(const VarNode *buf, int64_t s, int64_t e, size_t sz)
          : buffer(buf), start(s), end(e), size(sz) {}

      bool Intersects(const LiveInterval &other) const {
        return start <= other.end && other.start <= end;
      }
    };

    // The blocked ranges are always inspected in address order, independent
    // of the scheduling order. Endpoints are inclusive in time: operands of
    // the same operation must never be accidentally coalesced.
    struct UBPlacement {
      LiveInterval interval;
      size_t offset;
      size_t End() const { return offset + interval.size; }
    };

    struct UBLayout {
      std::vector<UBPlacement> placed;
      size_t bytes{0};

      size_t FirstFit(const LiveInterval &tile, int64_t fixed = -1) const {
        size_t offset = fixed < 0 ? 0 : static_cast<size_t>(fixed);
        for (const auto &other : placed) {
          if (offset + tile.size <= other.offset)
            break;
          if (!tile.Intersects(other.interval))
            continue;
          if (offset < other.End()) {
            ICHECK_LT(fixed, 0) << "Overlapping fixed UB buffers: " << tile.buffer->name_hint
                                << " and " << other.interval.buffer->name_hint;
            offset = other.End();
          }
        }
        return offset;
      }

      void Insert(const LiveInterval &tile, size_t offset) {
        bytes = std::max(bytes, offset + tile.size);
        auto it = std::lower_bound(placed.begin(), placed.end(), offset,
                                   [](const UBPlacement &p, size_t pos) { return p.offset < pos; });
        placed.insert(it, {tile, offset});
      }
    };

    // The first tile that does not fit identifies a prefix whose placement
    // needs to change. Move it earlier and retry. Two deterministic orders
    // avoid exponential enumeration and bound the work even on infeasible IR.
    static bool RepairUB(const UBLayout &reserved, std::vector<LiveInterval> tiles,
                         size_t limit, bool by_end, UBLayout *result) {
      // One placement scans and inserts into a sorted array, so the work per
      // attempt is quadratic in the number of tiles. Above the reference size
      // keep the same upper bound on pair checks instead of skipping repair.
      constexpr size_t kReferenceTiles = 32;
      const size_t count = tiles.size() + reserved.placed.size();
      size_t attempts = by_end ? 256 : 2048;
      if (count > kReferenceTiles)
        attempts = attempts * kReferenceTiles * kReferenceTiles / count / count;
      if (attempts == 0)
        return false;
      if (by_end)
        std::stable_sort(tiles.begin(), tiles.end(),
                         [](const auto &a, const auto &b) { return a.end < b.end; });

      for (size_t step = 0; step < attempts; ++step) {
        UBLayout layout = reserved;
        size_t i = 0;
        for (; i < tiles.size(); ++i) {
          const auto &tile = tiles[i];
          size_t offset = layout.FirstFit(tile);
          if (offset + tile.size > limit)
            break;
          layout.Insert(tile, offset);
        }
        if (i == tiles.size()) {
          *result = std::move(layout);
          return true;
        }
        if (i == 0)
          return false; // Fixed addresses alone block this tile.
        if (by_end) {
          auto here = tiles.begin() + i;
          std::rotate(tiles.begin() + step % i, here, here + 1);
        } else {
          std::swap(tiles[i], tiles[i - 1 - step % i]);
        }
      }
      return false;
    }

    void PlanUB() {
      const size_t limit = memory_limits_.at("shared.ub");
      UBLayout reserved;
      size_t fixed_bytes = 0;
      std::vector<LiveInterval> tiles;
      std::unordered_set<const VarNode *> merged;
      for (const auto &pair : ub_successor_)
        merged.insert(pair.second);
      // Preserve declaration order to break ties deterministically.
      for (const VarNode *buf : origin_buffer) {
        if (buffer_scopes_.at(buf) != "shared.ub" || merged.count(buf) || ub_views_.count(buf))
          continue;
        size_t size = buffer_sizes_.at(buf);
        auto fixed = pre_alloc_buffer_.find(buf->name_hint);
        if (fixed != pre_alloc_buffer_.end()) {
          int64_t offset = fixed->second;
          ICHECK(offset >= 0 && offset % 32 == 0 && static_cast<size_t>(offset) <= limit &&
                 size <= limit - offset)
              << "Invalid fixed UB address for " << buf->name_hint << ": " << offset;
          LiveInterval pinned{buf, 0, ub_phase_, size};
          reserved.Insert(pinned, reserved.FirstFit(pinned, offset));
          fixed_bytes += size;
          continue;
        }
        auto use = ub_lifetimes_.find(buf);
        if (use == ub_lifetimes_.end())
          tiles.emplace_back(buf, 0, ub_phase_, size);
        else {
          const VarNode *last = buf;
          while (ub_successor_.count(last))
            last = ub_successor_.at(last);
          tiles.emplace_back(buf, use->second.start, ub_lifetimes_.at(last).end, size);
        }
      }

      // Peak simultaneous live bytes bound every valid layout from below.
      ub_live_bytes_ = fixed_bytes;
      for (const auto &tile : tiles) {
        size_t live = fixed_bytes;
        for (const auto &other : tiles)
          if (other.start <= tile.start && tile.start <= other.end)
            live += other.size;
        ub_live_bytes_ = std::max(ub_live_bytes_, live);
      }

      const size_t lower_bound = std::max(ub_live_bytes_, reserved.bytes);
      // The optional path search uses declaration order for reproducible
      // vertex IDs. It does not model fixed offsets.
      std::vector<LiveInterval> path_tiles;
      if (path_steps_ && reserved.placed.empty() && tiles.size() <= AscendUBPathSearch::kMaxTiles)
        path_tiles = tiles;
      UBLayout best;
      auto try_layout = [&]() {
        UBLayout layout = reserved;
        for (const auto &tile : tiles)
          layout.Insert(tile, layout.FirstFit(tile));
        if (best.placed.empty() || layout.bytes < best.bytes)
          best = std::move(layout);
      };
      auto try_order = [&](auto compare) {
        std::stable_sort(tiles.begin(), tiles.end(), compare);
        try_layout();
      };
      try_order([](const auto &a, const auto &b) { return a.start < b.start; });
      if (ub_strategy_ != "reuse" && best.bytes > lower_bound) {
        try_order([](const auto &a, const auto &b) { return a.size > b.size; });
      }
      if (ub_strategy_ != "reuse" && best.bytes > lower_bound) {
        // Give the least flexible tiles first choice of addresses. Weight
        // each interfering tile by its footprint, even for short overlaps.
        std::unordered_map<const VarNode *, size_t> pressure;
        for (const auto &tile : tiles)
          for (const auto &other : tiles)
            if (tile.Intersects(other))
              pressure[tile.buffer] += other.size;
        try_order([&](const auto &a, const auto &b) {
          return pressure.at(a.buffer) > pressure.at(b.buffer);
        });
        // Only retry an overflow that fragmentation could explain. Defer
        // one high-pressure tile at a time, keeping the other tiles ordered.
        // Bound the number of layouts independently of the kernel size.
        constexpr size_t kMaxRetries = 16;
        if (lower_bound <= limit && best.bytes > limit) {
          for (size_t i = 0; i + 1 < tiles.size() && i < kMaxRetries; ++i) {
            auto first = tiles.begin() + i;
            std::rotate(first, first + 1, tiles.end());
            try_layout();
            if (best.bytes <= limit)
              break;
            std::rotate(first, tiles.end() - 1, tiles.end());
          }
        }
      }
      if (ub_strategy_ == "search" && best.bytes > limit && lower_bound <= limit) {
        // Try interference order first, then restart in last-use order.
        if (!RepairUB(reserved, tiles, limit, false, &best))
          RepairUB(reserved, tiles, limit, true, &best);
        if (best.bytes > limit && !path_tiles.empty()) {
          AscendUBPathSearch::Values offsets{};
          path_iterations_ = AscendUBPathSearch().Run(path_tiles, limit, path_steps_, &offsets);
          if (path_iterations_ > 0) {
            UBLayout layout;
            for (size_t i = 0; i < path_tiles.size(); ++i) {
              // Recheck each proposed address before passing it to codegen.
              size_t addr = layout.FirstFit(path_tiles[i], offsets[i]);
              ICHECK_EQ(addr % 32, 0);
              layout.Insert(path_tiles[i], addr);
            }
            best = std::move(layout);
          }
        }
      }
      // Check the budget once after comparing the original and split plans.
      ub_lower_bound_ = lower_bound;
      ub_bytes_ = best.bytes;
      for (const auto &placement : best.placed) {
        const VarNode *buf = placement.interval.buffer;
        address_map_[buf] = placement.offset;
        while (ub_successor_.count(buf)) {
          buf = ub_successor_.at(buf);
          address_map_[buf] = placement.offset;
        }
      }
    }

    struct Allocation {
      const VarNode *buffer;
      size_t offset;
      size_t size;
      bool is_reused;
    };

    class LinearScanAllocator {
    public:
      LinearScanAllocator(
          size_t memory_limit,
          const std::unordered_map<const VarNode *, int64_t> &pre_alloc_buffer)
          : memory_limit_(memory_limit), next_new_offset_(0),
            pre_alloc_buffer_(pre_alloc_buffer) {}

      std::vector<Allocation> allocate(std::vector<LiveInterval> &intervals,
                                       bool may_retry) {
        std::vector<Allocation> allocations;

        // PlanMemoryForScope has already sorted the intervals. Reordering
        // them here would also invalidate the buffer-to-interval mapping.
        for (auto &interval : intervals)
          buffer_map_[interval.buffer] = &interval;

        auto end_time_compare = [](const LiveInterval &a,
                                   const LiveInterval &b) {
          return a.end > b.end;
        };
        std::priority_queue<LiveInterval, std::vector<LiveInterval>,
                            decltype(end_time_compare)>
            active_queue(end_time_compare);

        std::vector<Allocation> active_allocations;
        std::vector<std::pair<size_t, size_t>> free_blocks;

        for (auto &interval : intervals) {
          DLOG(DEBUG) << "Processing: " << interval.buffer->name_hint << " ["
                      << interval.start << ", " << interval.end
                      << "] size=" << interval.size;

          while (!active_queue.empty() &&
                 active_queue.top().end <
                     interval.start) { // Free unactivate buffer
            const auto &expired = active_queue.top();

            auto it = std::find_if(active_allocations.begin(),
                                   active_allocations.end(),
                                   [&](const Allocation &alloc) {
                                     return alloc.buffer == expired.buffer;
                                   });
            if (it != active_allocations.end()) {
              free_blocks.emplace_back(it->offset, it->size);
              active_allocations.erase(it);

              DLOG(DEBUG) << "  Released for reuse: "
                          << expired.buffer->name_hint << " at offset "
                          << it->offset;
            }

            active_queue.pop();
          }

          mergeFreeBlocks(free_blocks);

          size_t allocated_offset;
          bool is_reused = false;

          auto pre_it = pre_alloc_buffer_.find(interval.buffer);
          if (pre_it != pre_alloc_buffer_.end()) { // Pre alloc
            allocated_offset = AlignUp(static_cast<size_t>(pre_it->second), 32);
            size_t allocated_end = allocated_offset + interval.size;

            for (const auto &active : active_allocations) {
              if (allocated_offset < active.offset + active.size &&
                  active.offset < allocated_offset + interval.size) {
                LOG(FATAL) << "Memory allocation failed for: "
                           << pre_it->first->name_hint
                           << " memory allocate conflict with: "
                           << interval.buffer->name_hint << " at "
                           << allocated_offset;
                continue;
              }
            }

            if (allocated_offset > next_new_offset_) {
              free_blocks.emplace_back(next_new_offset_,
                                       allocated_offset - next_new_offset_);
            }

            if (allocated_end > next_new_offset_) {
              next_new_offset_ = allocated_end;
            }

          } else { // Normal Alloc
            size_t new_memory_offset = AlignUp(next_new_offset_, 32);
            if (new_memory_offset + interval.size <= memory_limit_ &&
                !CheckConflict(new_memory_offset, interval)) {
              allocated_offset = new_memory_offset;
              next_new_offset_ = new_memory_offset + interval.size;
            } else {
              allocated_offset = findReusableBlock(interval, free_blocks);
              if (allocated_offset != static_cast<size_t>(-1)) {
                is_reused = true;
                DLOG(DEBUG) << "REUSED memory at offset: " << allocated_offset;
              } else if (may_retry) {
                return {};
              } else {
                LOG(FATAL) << "Memory allocation failed for: "
                           << interval.buffer->name_hint
                           << " required: " << interval.size
                           << ", new memory available: "
                           << (memory_limit_ - next_new_offset_);
                continue;
              }
            }
          }

          Allocation alloc{interval.buffer, allocated_offset, interval.size,
                           is_reused};
          allocations.push_back(alloc);
          active_allocations.push_back(alloc);
          active_queue.push(interval);

          if (is_reused) {
            removeFromFreeBlocks(allocated_offset, interval.size, free_blocks);
          }
        }

        size_t total_used = next_new_offset_;
        size_t reused_count =
            std::count_if(allocations.begin(), allocations.end(),
                          [](const Allocation &a) { return a.is_reused; });
        DLOG(DEBUG) << "Memory usage: " << total_used << "/" << memory_limit_
                    << " bytes (" << (total_used * 100.0 / memory_limit_)
                    << "%)";
        DLOG(DEBUG) << "Reused buffers: " << reused_count << "/"
                    << allocations.size();

        return allocations;
      }

    private:
      bool CheckConflict(size_t offset, const LiveInterval &current) {
        for (const auto &kv : pre_alloc_buffer_) {
          const LiveInterval *pre_interval = buffer_map_.at(kv.first);
          if (pre_interval->buffer == current.buffer)
            continue;

          if (current.start < pre_interval->end &&
              pre_interval->start < current.end) {
            size_t pre_offset = static_cast<size_t>(kv.second);
            size_t pre_size = pre_interval->size;
            if (offset < pre_offset + pre_size &&
                pre_offset < offset + current.size) {
              DLOG(DEBUG) << "Buffer " << kv.first->name_hint << " conflict at "
                          << pre_offset;
              return true;
            }
          }
        }
        return false;
      }

      void
      mergeFreeBlocks(std::vector<std::pair<size_t, size_t>> &free_blocks) {
        if (free_blocks.empty())
          return;

        std::sort(free_blocks.begin(), free_blocks.end());

        std::vector<std::pair<size_t, size_t>> merged;
        merged.push_back(free_blocks[0]);

        for (size_t i = 1; i < free_blocks.size(); ++i) {
          auto &last = merged.back();
          auto &current = free_blocks[i];

          if (last.first + last.second >= current.first) {
            size_t new_end = std::max(last.first + last.second,
                                      current.first + current.second);
            last.second = new_end - last.first;
          } else {
            merged.push_back(current);
          }
        }

        free_blocks = std::move(merged);
      }

      size_t
      findReusableBlock(const LiveInterval &current,
                        std::vector<std::pair<size_t, size_t>> &free_blocks) {

        std::sort(free_blocks.begin(), free_blocks.end());

        for (const auto &block : free_blocks) {
          if (block.second >= current.size) {
            size_t aligned_offset = AlignUp(block.first, 32);
            size_t available_after_align =
                block.second - (aligned_offset - block.first);

            if (available_after_align >= current.size &&
                !CheckConflict(aligned_offset, current)) {
              return aligned_offset;
            }
          }
        }

        // The tail-extension trick only applies when a free block exists and
        // abuts the bump pointer.  With an empty free list (e.g. the UB is
        // already exhausted by live tiles) indexing [size()-1] underflows and
        // segfaults; guard it and fall through to the allocation failure path.
        if (!free_blocks.empty()) {
          auto &last_block = free_blocks[free_blocks.size() - 1];
          if ((last_block.first + last_block.second) == next_new_offset_) {
            next_new_offset_ = memory_limit_;
            last_block.second = memory_limit_ - last_block.first;
            if (last_block.second >= current.size) {
              size_t aligned_offset = AlignUp(last_block.first, 32);
              size_t available_after_align =
                  last_block.second - (aligned_offset - last_block.first);

              if (available_after_align >= current.size &&
                  !CheckConflict(aligned_offset, current)) {
                return aligned_offset;
              }
            }
          }
        }
        return -1;
      }

      void removeFromFreeBlocks(
          size_t offset, size_t size,
          std::vector<std::pair<size_t, size_t>> &free_blocks) {
        auto it = free_blocks.begin();
        while (it != free_blocks.end()) {
          if (offset >= it->first && offset < it->first + it->second) {
            size_t block_start = it->first;
            size_t block_size = it->second;
            size_t allocated_end = offset + size;
            size_t block_end = block_start + block_size;

            it = free_blocks.erase(it);

            if (offset > block_start) {
              free_blocks.emplace_back(block_start, offset - block_start);
            }

            if (allocated_end < block_end) {
              free_blocks.emplace_back(allocated_end,
                                       block_end - allocated_end);
            }

            break;
          } else {
            ++it;
          }
        }
      }

      size_t memory_limit_;
      size_t next_new_offset_;
      const std::unordered_map<const VarNode *, int64_t> &pre_alloc_buffer_;
      std::unordered_map<const VarNode *, const LiveInterval *> buffer_map_;
    };

    // Index tail operations once. Traversing the entire allocation body
    // for each buffer repeatedly visits the same nested statements.
    void CollectPaddedOperands(const Stmt &body) {
      PostOrderVisit(body, [&](const ObjectRef &node) {
        const auto *call = node.as<CallNode>();
        if (!call)
          return;
        size_t operand;
        if (call->args.size() == 9 && (call->op.same_as(ascend_tail_compare()) ||
                                       call->op.same_as(ascend_tail_compare_scalar()))) {
          operand = 0;
        } else if ((call->args.size() == 12 || call->args.size() == 13) &&
                   call->op.same_as(ascend_tail_broadcast())) {
          operand = 2;
        } else {
          return;
        }
        const auto *ptr = call->args[operand].as<CallNode>();
        if (!ptr || !ptr->op.same_as(builtin::tvm_access_ptr()) || ptr->args.size() < 2)
          return;
        if (const auto *buf = ptr->args[1].as<VarNode>())
          padded_operands_[buf].push_back(call);
      });
    }

    size_t CalculateBufferSize(const AllocateNode *alloc) {
      size_t size_elements = 1;
      auto shape_it = external_shape_map_.find(alloc->buffer_var);
      if (shape_it != external_shape_map_.end() &&
          (*shape_it).second.size() == 4) {
        const auto &shape = (*shape_it).second;
        const IntImmNode *row = shape[0].as<IntImmNode>();
        const IntImmNode *col = shape[1].as<IntImmNode>();
        ICHECK(row && col) << "PTO physical buffer shape must be constant";
        size_elements = row->value * col->value;
      } else {
        for (const auto &extent : alloc->extents) {
          const IntImmNode *int_imm = extent.as<IntImmNode>();
          ICHECK(int_imm) << "Extent must be an integer constant";
          size_elements *= int_imm->value;
        }
      }

      // Sub-byte dtypes (e.g. int4) are nibble-packed in the AscendC memory
      // model: two elements share one byte. DataType::bytes() rounds up to 1
      // byte per element, which would over-allocate such buffers by 2x, so
      // compute the byte footprint from the exact bit width.
      size_t size_bits =
          size_elements * alloc->dtype.bits() * alloc->dtype.lanes();
      size_t size_bytes = (size_bits + 7) / 8;
      auto padded = padded_operands_.find(alloc->buffer_var.get());
      if (padded == padded_operands_.end())
        return AlignUp(size_bytes, 32);

      // Packed compare results and short row-broadcast sources occupy
      // one 32-byte block per row, regardless of the logical access shape.
      for (const auto *call : padded->second) {
        if (call->op.same_as(ascend_tail_broadcast())) {
          const bool has_tmp = call->args[3].as<CallNode>() != nullptr;
          const size_t shape_index = has_tmp ? 5 : 4;
          const auto *rows = call->args[shape_index + 2].as<IntImmNode>();
          const auto *cols = call->args[shape_index + 3].as<IntImmNode>();
          ICHECK(rows && cols) << "tail broadcast source shape must be static";
          const size_t row_bits = static_cast<size_t>(cols->value) *
                                  alloc->dtype.bits() * alloc->dtype.lanes();
          if (rows->value > 0 && (row_bits + 7) / 8 < 32)
            size_bytes = std::max(size_bytes, static_cast<size_t>(rows->value) * 32);
        } else if (alloc->dtype == DataType::UInt(8)) {
          const auto *rows = call->args[6].as<IntImmNode>();
          ICHECK(rows) << "tail compare physical rows must be static";
          size_bytes = std::max(size_bytes, static_cast<size_t>(rows->value) * 32);
        }
      }
      return AlignUp(size_bytes, 32);
    }

    void UpdateStmtAttr(const Object *stmt, size_t level) {
      stmt_attrs_[stmt] = StmtAttr{level};
    }

    bool IsNPUSharedMemory(Var buffer_var) {
      std::string scope = GetPtrStorageScope(buffer_var);
      return memory_limits_.count(scope) > 0;
    }

    std::unordered_map<const VarNode *, AllocEntry>
        alloc_info_; // buffer allocation and level
    std::unordered_map<const VarNode *, int64_t>
        address_map_; // buffer address map
    std::unordered_map<const VarNode *, std::string>
        buffer_scopes_; // buffer scope(UB/L1..)
    std::unordered_map<const VarNode *, size_t>
        buffer_sizes_; // buffer bytes size
    std::unordered_map<const VarNode *, std::vector<const CallNode *>> padded_operands_;
    // Layout map used to size PTO 4D tiles by physical footprint.
    Map<Var, Array<PrimExpr>> external_shape_map_;
    std::unordered_map<const VarNode *, size_t>
        first_use_; // buffer first use stmt scope
    std::unordered_map<std::string, int>
        memory_limits_; // buffer scope max limits
    std::unordered_map<const Object *, StmtAttr>
        stmt_attrs_; // stmt operation level
    std::unordered_map<const Object *, EventEntry>
        event_map_; // stmt gen/kill event
    std::unordered_map<std::string, int64_t>
        pre_alloc_buffer_;              // pre alloction buffer address map
    std::vector<StmtEntry> linear_seq_; // linear stmt node scopes and levels
    std::vector<StmtEntry> scope_;      // temp stmt node scopes and levels
    std::vector<const VarNode *> origin_buffer; // original buffer list
    std::unordered_set<std::string>
        buffer_names_; // buffer names for duplicate check
    std::vector<const VarNode *>
        tmp_buffers; // temp buffer list for memory planning
    std::vector<std::pair<int64_t, int64_t>>
        loop_intervals_; // [begin, end] index pairs for each loop
    std::unordered_map<const VarNode *, std::set<int64_t>>
        buffer_touch_indices_; // buffer -> sorted touch indices

    size_t scope_level_{0};
    bool memory_auto_plan{false};
    String ub_strategy_;
    bool auto_sync_;
    int path_steps_;
    AscendUBLiveRangeSplit::Proof proof_;
    int path_iterations_{0};
    M300BroadcastWork work_;
    int64_t flat_trips_{0};
    bool strict_coalesce_{false};
    bool after_full_barrier_{false};
    bool allow_inplace_{false};
    bool allow_loop_reuse_{false};
    bool retry_ub_ties_{false};
    bool in_flat_loop_{false};
    const VarNode *loop_overwrite_{nullptr};
    std::unordered_map<const VarNode *, bool> loop_first_write_;
    std::unordered_map<const VarNode *, const VarNode *> ub_views_;
    std::unordered_map<const VarNode *, const VarNode *> ub_successor_;
    int ub_control_depth_{0};
    int64_t ub_phase_{0};
    struct UBUse {
      int64_t start;
      int64_t end;
    };
    std::unordered_map<const VarNode *, UBUse> ub_lifetimes_;
    size_t ub_bytes_{0};
    size_t ub_live_bytes_{0};
    size_t ub_lower_bound_{0};
  };
};

tvm::transform::Pass AscendMemoryPlanning() {
  auto pass_func = [=](PrimFunc f, IRModule m, PassContext ctx) {
    auto new_func = AscendMemoryPlanning::Substitute(std::move(f), ctx);
    return new_func;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendMemoryPlanning", {});
}

TVM_REGISTER_GLOBAL("tl.transform.AscendMemoryPlanning")
    .set_body_typed(AscendMemoryPlanning);

} // namespace tl
} // namespace tvm
