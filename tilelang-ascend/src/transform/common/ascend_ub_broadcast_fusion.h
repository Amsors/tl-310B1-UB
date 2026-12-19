// Licensed under the MIT License.

#pragma once

#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend_ub_broadcast.h"

namespace tvm {
namespace tl {

// Fuse FP32 Broadcast -> Mul before placement without moving pointer arithmetic.
// Track each statement occurrence, including repeated uses of a single Evaluate node.
class AscendUBBroadcastFusion {
 public:
  using FlatLoop = std::function<bool(const ForNode *)>;
  using Shapes = DenseUBBroadcast::Shapes;

  AscendUBBroadcastFusion(DenseUBBroadcast::Operand operand, FlatLoop flat, String mode)
      : full_(std::move(operand)), flat_(std::move(flat)), mode_(std::move(mode)) {}

  PrimFunc Rewrite(PrimFunc func) {
    shapes_ = func->GetAttr<Shapes>("logic_buffer_shapes").value_or(Shapes{});
    Stmt body = func->body;
    std::vector<Var> order;
    while (true) {
      if (const auto *attr = body.as<AttrStmtNode>()) {
        const auto *value = attr->value.as<IntImmNode>();
        if (!value ||
            !((attr->attr_key == "thread_extent" && value->value > 0) || VectorScope(attr)))
          return func;
        body = attr->body;
      } else if (const auto *alloc = body.as<AllocateNode>()) {
        if (!is_one(alloc->condition) || !alloc->annotations.empty() ||
            alloc->ConstantAllocationSize() <= 0)
          return func;
        const Var &var = alloc->buffer_var;
        if (alloc->dtype == DataType::Float(32)) order.push_back(var);
        if (alloc->dtype == DataType::UInt(8))
          scratch_[var.get()] = alloc->ConstantAllocationSize();
        body = alloc->body;
      } else {
        break;
      }
    }
    if (scratch_.empty() || !Collect(body)) return func;
    Replace replace;
    for (const Var &var : order) {
      auto it = refs_.find(var.get());
      if (it == refs_.end() || it->second.size() < 2) continue;
      const auto &uses = it->second;
      if (sites_[uses[0]].bc.dst != var.get()) continue;
      if (TryGroup(var.get(), uses, &replace)) replace.erase.insert(var.get());
    }
    if (replace.drop.empty()) return func;
    for (const auto &[var, size] : scratch_) {
      auto it = refs_.find(var);
      if (it == refs_.end()) continue;
      bool unused = true;
      for (size_t pos : it->second) unused &= replace.drop.count(pos) != 0;
      if (unused) replace.erase.insert(var);
    }

    Stmt result = replace(func->body);
    ICHECK_EQ(replace.position, sites_.size());
    auto *node = func.CopyOnWrite();
    node->body = std::move(result);
    auto *attrs = node->attrs.CopyOnWrite();
    for (const auto *key : {"initial_buffer_shapes", "buffer_shapess", "logic_buffer_shapes"}) {
      if (!attrs->dict.count(key)) continue;
      auto shapes = Downcast<Shapes>(attrs->dict.at(key));
      for (const auto *v : replace.erase) {
        auto var = GetRef<Var>(v);
        if (shapes.count(var)) shapes.erase(var);
      }
      attrs->dict.Set(key, shapes);
    }
    const char *key = "tl.ascend_ub_split_origins";
    if (attrs->dict.count(key)) {
      auto origins = Downcast<Map<String, String>>(attrs->dict.at(key));
      for (const auto *v : replace.erase)
        if (origins.count(v->name_hint)) origins.erase(v->name_hint);
      if (origins.empty())
        attrs->dict.erase(key);
      else
        attrs->dict.Set(key, origins);
    }
    attrs->dict.Set("tl.ascend_ub_fused_broadcasts", Integer(replace.drop.size()));
    attrs->dict.Set("tl.ascend_ub_fused_muls", Integer(replace.muls.size()));
    return func;
  }

 private:
  struct Site {
    const CallNode *call;
    size_t loop;
    DenseUBBroadcast bc;
  };

  struct Replace : public StmtMutator {
    size_t position{0};
    std::unordered_set<const VarNode *> erase;
    std::unordered_set<size_t> drop;
    std::unordered_map<size_t, PrimExpr> muls;

    Stmt VisitStmt_(const AllocateNode *op) final {
      if (erase.count(op->buffer_var.get())) return VisitStmt(op->body);
      return StmtMutator::VisitStmt_(op);
    }

    Stmt VisitStmt_(const EvaluateNode *op) final {
      size_t pos = position++;
      // StmtMutator flattens the containing SeqStmt and removes Evaluate(0).
      if (drop.count(pos)) return Evaluate(0);
      auto it = muls.find(pos);
      return it == muls.end() ? GetRef<Stmt>(op) : Evaluate(it->second, op->span);
    }
  };

  static bool VectorScope(const AttrStmtNode *attr) {
    return attr->attr_key == "resource_scope" && attr->node.as<IntImmNode>() &&
           DenseUBBroadcast::Number(attr->value) == 1;
  }

  static bool Known(const CallNode *call) {
    const auto &op = call->op;
    if (op.same_as(builtin::call_extern())) {
      const auto *name = call->args.empty() ? nullptr : call->args[0].as<StringImmNode>();
      if (!name) return false;
      const std::string s = name->value;
      return s.rfind("tl::ascend::copy_gm_to_ub<", 0) == 0 ||
             s.rfind("tl::ascend::copy_ub_to_gm<", 0) == 0 ||
             s.rfind("tl::ascend::copy_ub_to_ub<", 0) == 0;
    }
    return op.same_as(ascend_pipe_barrier()) || op.same_as(ascend_fill()) ||
           op.same_as(ascend_reduce()) || op.same_as(ascend_broadcast()) ||
           op.same_as(ascend_mul()) || op.same_as(ascend_mul_add_dst()) ||
           op.same_as(ascend_muls()) || op.same_as(ascend_max()) || op.same_as(ascend_add()) ||
           op.same_as(ascend_adds()) || op.same_as(ascend_sqrt()) || op.same_as(ascend_div()) ||
           op.same_as(ascend_abs()) || op.same_as(ascend_cast()) || op.same_as(ascend_round()) ||
           op.same_as(ascend_clamp());
  }

  bool Collect(const Stmt &stmt, size_t loop = 0) {
    if (auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &child : seq->seq)
        if (!Collect(child, loop)) return false;
      return true;
    }
    if (auto *iter = stmt.as<ForNode>()) {
      if (loop || !flat_(iter) || !iter->annotations.empty() || iter->thread_binding.defined())
        return false;
      return Collect(iter->body, ++loop_id_);
    }
    if (auto *attr = stmt.as<AttrStmtNode>()) {
      // RMSNorm attaches a vector scope to each standalone barrier.
      auto *eval = attr->body.as<EvaluateNode>();
      auto *call = eval ? eval->value.as<CallNode>() : nullptr;
      return VectorScope(attr) && call && call->op.same_as(ascend_pipe_barrier()) &&
             Collect(attr->body, loop);
    }
    auto *eval = stmt.as<EvaluateNode>();
    auto *call = eval ? eval->value.as<CallNode>() : nullptr;
    if (!call || !Known(call)) return false;
    size_t pos = sites_.size();
    bool safe = true;
    PostOrderVisit(eval->value, [&](const ObjectRef &obj) {
      if (const auto *var = obj.as<VarNode>()) refs_[var].push_back(pos);
      if (obj.as<BufferLoadNode>()) safe = false;
      const auto *nested = obj.as<CallNode>();
      if (nested && nested != call && !nested->op.same_as(builtin::tvm_access_ptr()) &&
          !nested->op.same_as(Op::Get("tir.type_annotation")))
        safe = false;
    });
    if (!safe) return false;
    DenseUBBroadcast bc;
    if (!bc.Match(call, shapes_, scratch_, full_) ||
        (mode_ != "both" && mode_ != (bc.axis ? "axis1" : "axis0")))
      bc = {};
    sites_.push_back({call, loop, bc});
    return true;
  }

  // The workspace is scratch, never a live output. Reject any other use,
  // including a hidden read through an additional argument.
  bool ScratchOnly(const VarNode *tmp) const {
    for (size_t pos : refs_.at(tmp)) {
      const auto *call = sites_[pos].call;
      if (!(call->op.same_as(ascend_reduce()) || call->op.same_as(ascend_broadcast())) ||
          call->args.size() < 4)
        return false;
      const auto *ptr = UBTypedPointer(call->args[3]);
      if (!ptr || ptr->args[1].as<VarNode>() != tmp ||
          DenseUBBroadcast::Number(ptr->args[2]) != 0 ||
          DenseUBBroadcast::Number(ptr->args[3]) <= 0 ||
          DenseUBBroadcast::Number(ptr->args[4]) != 2)
        return false;
      for (size_t i = 0; i < call->args.size(); ++i)
        if (i != 3 && UsesVar(call->args[i], [tmp](const VarNode *v) { return tmp == v; }))
          return false;
    }
    return true;
  }

  bool MatchesMul(const DenseUBBroadcast &bc, const CallNode *mul) const {
    const auto &a = mul->args;
    int64_t count = bc.rows * bc.cols;
    if (!mul->op.same_as(ascend_mul()) || a.size() != 4 || DenseUBBroadcast::Number(a[3]) != count)
      return false;
    const auto *out = DenseUBBroadcast::FloatBuffer(a[0], count, 2, full_);
    const auto *x = DenseUBBroadcast::FloatBuffer(a[1], count, 1, full_);
    const auto *rhs = DenseUBBroadcast::FloatBuffer(a[2], count, 1, full_);
    return rhs == bc.dst && out != rhs && x != rhs && out != bc.src && x != bc.src &&
           DenseUBBroadcast::Shape(shapes_, out, bc.rows, bc.cols) &&
           DenseUBBroadcast::Shape(shapes_, x, bc.rows, bc.cols);
  }

  bool TryGroup(const VarNode *dst, const std::vector<size_t> &uses, Replace *replace) const {
    // Either every definition is consumed immediately within the same
    // region, or one top-level definition dominates all reads. For the
    // latter the compact vector must be untouched through every back edge.
    const auto &first = sites_[uses[0]];
    if (!ScratchOnly(first.bc.tmp)) return false;
    const bool stable = !first.loop && refs_.at(first.bc.src).back() == uses[0];
    if (stable) {
      for (size_t i = 1; i < uses.size(); ++i)
        if (!MatchesMul(first.bc, sites_[uses[i]].call)) return false;
    } else {
      if (uses.size() % 2) return false;
      for (size_t i = 0; i < uses.size(); i += 2) {
        const auto &def = sites_[uses[i]];
        const auto &mul = sites_[uses[i + 1]];
        if (def.bc.dst != dst || uses[i + 1] != uses[i] + 1 || def.loop != mul.loop ||
            !ScratchOnly(def.bc.tmp) || !MatchesMul(def.bc, mul.call))
          return false;
      }
    }
    for (size_t i = 1; i < uses.size(); i += stable ? 1 : 2) {
      size_t pos = uses[i];
      size_t def = stable ? uses[0] : uses[i - 1];
      const auto &bc = sites_[def];
      const auto *mul = sites_[pos].call;
      const auto &a = bc.call->args;
      replace->drop.insert(def);
      replace->muls.emplace(
          pos,
          Call(mul->dtype, ascend_m300_broadcast_mul(),
               {mul->args[0], mul->args[1], a[2], Integer(bc.bc.axis), a[5], a[6]}, mul->span));
    }
    return true;
  }

  DenseUBBroadcast::Operand full_;
  FlatLoop flat_;
  String mode_;
  Shapes shapes_;
  DenseUBBroadcast::Scratch scratch_;
  std::vector<Site> sites_;
  size_t loop_id_{0};
  std::unordered_map<const VarNode *, std::vector<size_t>> refs_;
};

}  // namespace tl
}  // namespace tvm
