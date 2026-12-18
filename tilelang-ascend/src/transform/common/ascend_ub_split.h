// Licensed under the MIT License.

#pragma once

#include <tvm/tir/builtin.h>
#include <tvm/tir/stmt_functor.h>

#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../op/ascend.h"

namespace tvm {
namespace tl {

// Build a candidate *before* assigning addresses. A web is the set of
// instructions reached by one independent definition of a UB temporary.
// Only the planner can decide if giving those webs separate bases pays off.
class AscendUBLiveRangeSplit {
 public:
  using Operand = std::function<const VarNode *(const PrimExpr &, int64_t, int)>;
  using FlatLoop = std::function<bool(const ForNode *)>;
  using Shapes = Map<Var, Array<PrimExpr>>;
  using DMATiles = std::unordered_set<const VarNode *>;

  AscendUBLiveRangeSplit(Operand full_operand, FlatLoop flat_loop)
      : full_operand_(std::move(full_operand)), flat_loop_(std::move(flat_loop)) {}

  PrimFunc Rewrite(PrimFunc f, DMATiles *dma = nullptr) {
    shapes_ = f->GetAttr<Shapes>("logic_buffer_shapes").value_or(Shapes{});
    if (dma) {
      for (const auto &entry : f->buffer_map) {
        if (entry.second.scope() == "global" && entry.second->dtype == DataType::Float(16))
          inputs_.insert(entry.second->data.get());
      }
      if (inputs_.empty()) return f;
    }
    auto body = f->body;
    // No conditional lifetimes, local allocations inside control flow, or
    // pointers bound through Let. Only the constant vector-kernel prologue.
    while (true) {
      if (const auto *attr = body.as<AttrStmtNode>()) {
        const auto *value = attr->value.as<IntImmNode>();
        if (!value || !((attr->attr_key == "thread_extent" && value->value > 0) ||
                        (attr->attr_key == "resource_scope" && value->value == 1)))
          return f;
        body = attr->body;
      } else if (const auto *alloc = body.as<AllocateNode>()) {
        if (!is_one(alloc->condition) || !alloc->annotations.empty() ||
            alloc->ConstantAllocationSize() <= 0)
          return f;
        const Var &var = alloc->buffer_var;
        names_.insert(var->name_hint);
        bool half = dma && alloc->dtype == DataType::Float(16);
        if ((alloc->dtype == DataType::Float(32) || half) && Dense(shapes_, var)) {
          if (half) half_.insert(var.get());
          order_.push_back(var);
          webs_.try_emplace(var.get());
        }
        body = alloc->body;
      } else {
        break;
      }
    }
    if (webs_.empty() || !Analyze(body)) return f;

    // Names are also keys in AscendC codegen and synchronization. Use
    // declaration order, never hash iteration order, to break naming ties.
    for (const Var &p : f->params) names_.insert(p->name_hint);
    for (const auto &entry : f->buffer_map) names_.insert(entry.second->data->name_hint);
    PostOrderVisit(f->body, [&](const ObjectRef &obj) {
      if (const auto *v = obj.as<VarNode>()) names_.insert(v->name_hint);
    });
    Rename rename(n_stmts_);
    Map<String, String> origins;
    for (const Var &var : order_) {
      auto it = webs_.find(var.get());
      if (it == webs_.end()) continue;
      const auto &webs = it->second;
      for (size_t i = 1; i < webs.size(); ++i) {
        auto name = std::string(var->name_hint) + "_ubv" + std::to_string(i);
        while (!names_.insert(name).second) name += "_";
        Var fresh(name, var->type_annotation, var->span);
        if (half_.count(var.get())) {
          dma->insert(var.get());
          dma->insert(fresh.get());
        }
        origins.Set(fresh->name_hint, var->name_hint);
        rename.copies[var.get()].push_back(fresh);
        for (size_t pos : webs[i]) rename.uses[pos].Set(var, fresh);
      }
    }
    if (origins.empty() || (dma && dma->empty())) return f;

    Stmt rewritten = rename(f->body);
    ICHECK_EQ(rename.position, n_stmts_);
    auto *node = f.CopyOnWrite();
    node->body = std::move(rewritten);
    auto *attrs = node->attrs.CopyOnWrite();
    for (const auto *key : {"initial_buffer_shapes", "buffer_shapess", "logic_buffer_shapes"}) {
      if (!attrs->dict.count(key)) continue;
      auto updated = Downcast<Shapes>(attrs->dict.at(key));
      for (const auto &entry : rename.copies) {
        auto shape = updated.Get(GetRef<Var>(entry.first));
        if (shape.defined())
          for (const auto &copy : entry.second) updated.Set(copy, shape.value());
      }
      attrs->dict.Set(key, updated);
    }
    attrs->dict.Set("tl.ascend_ub_split_origins", origins);
    return f;
  }

 private:
  // FullUBOperand already checks byte alignment and logical element count.
  // In addition, don't cut through row padding even if totals happen to match.
  static bool Dense(const Shapes &shapes, const Var &var) {
    auto shape = shapes.Get(var);
    if (!shape.defined()) return true;
    const auto &dims = shape.value();
    if (dims.size() != 4) return false;
    for (size_t i = 0; i < 2; ++i) {
      const auto *physical = dims[i].as<IntImmNode>();
      const auto *valid = dims[i + 2].as<IntImmNode>();
      if (!physical || !valid || physical->value <= 0 || physical->value != valid->value)
        return false;
    }
    return true;
  }

  void Exclude(const PrimExpr &expr) {
    PostOrderVisit(expr, [&](const ObjectRef &obj) {
      if (const auto *v = obj.as<VarNode>()) webs_.erase(v);
      if (const auto *read = obj.as<BufferLoadNode>()) webs_.erase(read->buffer->data.get());
    });
  }

  // An access_ptr's first argument must be the inert type annotation,
  // not an arbitrary expression with the same dtype hiding another read.
  static const CallNode *TypedPointer(const PrimExpr &arg) {
    const auto *ptr = arg.as<CallNode>();
    if (!ptr || !ptr->op.same_as(builtin::tvm_access_ptr()) || ptr->args.size() != 5)
      return nullptr;
    const auto *tag = ptr->args[0].as<CallNode>();
    static const Op &annotation = Op::Get("tir.type_annotation");
    return tag && tag->op.same_as(annotation) && tag->args.empty() ? ptr : nullptr;
  }

  const VarNode *OperandBuffer(const PrimExpr &arg, int64_t count, int mask) const {
    const auto *ptr = TypedPointer(arg);
    if (!ptr) return nullptr;
    DataType dtype = ptr->args[0].dtype();
    if (dtype != DataType::Float(32) &&
        (dtype != DataType::Float(16) || !half_.count(ptr->args[1].as<VarNode>())))
      return nullptr;
    return full_operand_(arg, count, mask);
  }

  // The template pitch controls DataCopyPad, while arguments 4 and 5 give
  // the actual rectangle. Never infer a kill just from the destination
  // access_ptr: a tail or a padded row can have the same pointer extent.
  const VarNode *DenseLoad(const Array<PrimExpr> &args) const {
    if (half_.empty() || args.size() != 9) return nullptr;
    const auto *stride = args[3].as<IntImmNode>();
    const auto *rows = args[4].as<IntImmNode>();
    const auto *cols = args[5].as<IntImmNode>();
    const auto *m = args[7].as<IntImmNode>();
    const auto *n = args[8].as<IntImmNode>();
    if (!stride || !rows || !cols || !m || !n || !args[6].as<FloatImmNode>() || m->value <= 0 ||
        m->value > 4095 || n->value <= 0 || n->value > 32767 || rows->value != m->value ||
        args[6].dtype() != DataType::Float(16) || cols->value != n->value || cols->value % 16 ||
        stride->value < n->value || stride->value > 0x7fffffff)
      return nullptr;
    std::string name = "tl::ascend::copy_gm_to_ub<half, " + std::to_string(n->value) + ", " +
                       std::to_string(m->value) + ">";
    if (args[0].as<StringImmNode>()->value != name) return nullptr;
    int64_t count = m->value * n->value;
    const VarNode *dst = OperandBuffer(args[2], count, 2);
    if (!dst || !half_.count(dst)) return nullptr;
    auto shape = shapes_.Get(GetRef<Var>(dst));
    if (!shape.defined() || shape.value()[0].as<IntImmNode>()->value != m->value ||
        shape.value()[1].as<IntImmNode>()->value != n->value)
      return nullptr;
    const auto *src = TypedPointer(args[1]);
    if (!src || src->args[0].dtype() != DataType::Float(16) ||
        !inputs_.count(src->args[1].as<VarNode>()) ||
        !(src->args[2].dtype().is_int() || src->args[2].dtype().is_uint()) ||
        src->args[2].dtype().lanes() != 1)
      return nullptr;
    const auto *extent = src->args[3].as<IntImmNode>();
    const auto *mask = src->args[4].as<IntImmNode>();
    if (!extent || extent->value != count || !mask || mask->value != 1) return nullptr;
    // A varying GM index is fine. It must not itself read a UB value or
    // hide a pointer escape. Reject calls, loads and handle-valued indices.
    bool safe = true;
    PostOrderVisit(src->args[2], [&](const ObjectRef &node) {
      if (node.as<CallNode>() || node.as<BufferLoadNode>() ||
          (node.as<VarNode>() && node.as<VarNode>()->dtype.is_handle()))
        safe = false;
    });
    return safe ? dst : nullptr;
  }

  bool Analyze(const Stmt &stmt) {
    if (const auto *loop = stmt.as<ForNode>()) {
      if (!flat_loop_(loop) || !loop->annotations.empty() || loop->thread_binding.defined())
        return false;
      // IsFlatLoop guarantees a nonempty positive-trip serial loop with
      // direct calls only. One static definition site gets one address,
      // reused on every trip. The last definition dominates the loop exit.
      loop_begin_ = n_stmts_;
      for (const auto &item : loop->body.as<SeqStmtNode>()->seq) {
        if (!AnalyzeCall(item)) return false;
      }
      loop_begin_ = 0;
      return true;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &item : seq->seq) {
        if (!Analyze(item)) return false;
      }
      return true;
    }
    return AnalyzeCall(stmt);
  }

  bool AnalyzeCall(const Stmt &stmt) {
    const auto *eval = stmt.as<EvaluateNode>();
    const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
    if (!call) return false;
    size_t pos = n_stmts_++;
    const auto &op = call->op;
    const auto &args = call->args;
    // Opaque operations could change vector masks, retain pointers, or bind
    // a view. Accept only proven dense loads as definitions.
    if (op.same_as(builtin::call_extern())) {
      const auto *s = args.empty() ? nullptr : args[0].as<StringImmNode>();
      if (!s) return false;
      std::string name = s->value;
      if (name.rfind("tl::ascend::copy_gm_to_ub<", 0) != 0 &&
          name.rfind("tl::ascend::copy_ub_to_gm<", 0) != 0 &&
          name.rfind("tl::ascend::copy_ub_to_ub<", 0) != 0)
        return false;
      if (const auto *dst = DenseLoad(args)) {
        Record(dst, pos, true);
        return true;
      }
      Exclude(eval->value);
      return true;
    }
    if (op.same_as(ascend_pipe_barrier()) || op.same_as(ascend_fill()) ||
        op.same_as(ascend_reduce()) || op.same_as(ascend_broadcast()) ||
        op.same_as(ascend_clamp()) || op.same_as(ascend_round()) || op.same_as(ascend_max()) ||
        op.same_as(ascend_mul_add_dst())) {
      Exclude(eval->value);
      return true;
    }
    const bool binary =
        op.same_as(ascend_add()) || op.same_as(ascend_mul()) || op.same_as(ascend_div());
    const bool scalar = op.same_as(ascend_muls()) || op.same_as(ascend_adds());
    const bool unary =
        op.same_as(ascend_exp()) || op.same_as(ascend_abs()) || op.same_as(ascend_sqrt());
    const bool cast = op.same_as(ascend_cast());
    const bool reduce = op.same_as(ascend_wholereducesum());
    if (!(binary || scalar || unary || cast || reduce)) return false;
    const auto *count = args.empty() ? nullptr : args.back().as<IntImmNode>();
    size_t arity = reduce ? 7 : (unary ? 3 : 4);
    if (!count || count->value <= 0 || args.size() != arity ||
        (scalar && !args[2].as<FloatImmNode>() && !args[2].as<IntImmNode>()) ||
        (cast && !args[2].as<StringImmNode>())) {
      Exclude(eval->value);
      return true;
    }

    // The write bit on access_ptr alone does not prove coverage. Only
    // contiguous count forms can kill the old value. A reduction destination
    // and the inputs of an in-place update must keep the previous definition.
    const VarNode *dst = reduce ? nullptr : OperandBuffer(args[0], count->value, 2);
    // The only accepted uses of a half tile are a full GM load and a
    // full read by Cast. In particular a vector write invalidates it.
    if (!dst || half_.count(dst)) Exclude(args[0]);
    bool independent = dst != nullptr;
    for (size_t i = 1; i < args.size(); ++i) {
      int64_t n = count->value;
      if (reduce && i == 1) {
        const auto *ptr = args[i].as<CallNode>();
        const auto *extent = ptr && ptr->args.size() == 5 ? ptr->args[3].as<IntImmNode>() : nullptr;
        n = extent ? extent->value : 0;
      }
      if (i == 1 || (binary && i == 2)) {
        if (const auto *src = OperandBuffer(args[i], n, 1)) {
          if (half_.count(src) && (!cast || !dst || half_.count(dst) ||
                                   args[2].as<StringImmNode>()->value != "CAST_NONE"))
            webs_.erase(src);
          if (src == dst) independent = false;
          Record(src, pos, false);
          continue;
        }
      }
      Exclude(args[i]);
    }
    if (dst) Record(dst, pos, independent);
    return true;
  }

  void Record(const VarNode *var, size_t pos, bool definition) {
    auto it = webs_.find(var);
    if (it == webs_.end()) return;
    auto &webs = it->second;
    // A read before the first overwrite in a loop could reach the final
    // definition from the *previous* iteration. Reject this entire object.
    if (!definition && (webs.empty() || webs.back().back() < loop_begin_)) {
      webs_.erase(it);
      return;
    }
    if (definition) webs.emplace_back();
    auto &web = webs.back();
    if (web.empty() || web.back() != pos) web.push_back(pos);
  }

  // A single Evaluate node can occur repeatedly in a SeqStmt. Rewrite
  // occurrences, not node identities. The first web keeps the original Var.
  struct Rename : public StmtMutator {
    explicit Rename(size_t count) : uses(count) {}

    Stmt VisitStmt_(const EvaluateNode *op) final {
      const auto &map = uses.at(position++);
      auto stmt = GetRef<Stmt>(op);
      return map.empty() ? stmt : tir::Substitute(stmt, map);
    }

    Stmt VisitStmt_(const AllocateNode *op) final {
      Stmt result = StmtMutator::VisitStmt_(op);
      auto it = copies.find(op->buffer_var.get());
      if (it == copies.end()) return result;
      auto alloc = Downcast<Allocate>(result);
      auto *node = alloc.CopyOnWrite();
      for (auto v = it->second.rbegin(); v != it->second.rend(); ++v) {
        node->body = Allocate(*v, node->dtype, node->extents, node->condition, node->body,
                              node->annotations, node->span);
      }
      return alloc;
    }

    size_t position{0};
    std::vector<Map<Var, PrimExpr>> uses;
    std::unordered_map<const VarNode *, std::vector<Var>> copies;
  };

  Operand full_operand_;
  FlatLoop flat_loop_;
  Shapes shapes_;
  DMATiles half_;
  DMATiles inputs_;
  size_t loop_begin_{0};
  size_t n_stmts_{0};
  std::unordered_set<std::string> names_;
  std::vector<Var> order_;
  std::unordered_map<const VarNode *, std::vector<std::vector<size_t>>> webs_;
};

}  // namespace tl
}  // namespace tvm
