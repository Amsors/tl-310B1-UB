// Licensed under the MIT License.

#pragma once

#include <string>
#include <utility>

#include "ascend_ub_broadcast.h"

namespace tvm {
namespace tl {

// Empirical M300 prefilter. Count occurrences, not unique CallNode pointers.
// The original fusion proof, measured span and final budget remain mandatory.
struct M300BroadcastWork {
  bool eligible{true};
  int sites{0};
  void Observe(const CallNode *call, int64_t trips) {
    const auto &a = call->args;
    if (a.size() != 9) return;
    const auto *tag = a[0].as<StringImmNode>();
    if (!tag || tag->value != "Broadcast<float, 2, 0, false>") return;
    ++sites;
    const auto rows = DenseUBBroadcast::Number(a[5]);
    const auto width = DenseUBBroadcast::Number(a[6]);
    eligible &=
        trips >= 2 && rows >= 16 && rows <= 64 && width >= 64 && width <= 256 && width % 32 == 0;
  }

  bool Try() const { return eligible && sites >= 2; }

  bool Confirm(const PrimFunc &func) const {
    auto defs = func->GetAttr<Integer>("tl.ascend_ub_fused_broadcasts");
    auto muls = func->GetAttr<Integer>("tl.ascend_ub_fused_muls");
    return Try() && defs.defined() && muls.defined() && defs.value()->value == sites &&
           muls.value()->value == sites;
  }
};

// The extended destructive-update candidate is intentionally narrow. Only
// straight-line M300 vector code, ordinary DMA, and inert pointer tags. In
// particular, a view, loop, mask setter or retaining call rejects the region.
inline bool M300CanCoalesce(const Stmt &stmt) {
  if (const auto *alloc = stmt.as<AllocateNode>())
    return is_one(alloc->condition) && alloc->annotations.empty() &&
           alloc->ConstantAllocationSize() > 0 && M300CanCoalesce(alloc->body);
  if (const auto *attr = stmt.as<AttrStmtNode>()) {
    auto n = DenseUBBroadcast::Number(attr->value);
    const bool grid = attr->value.as<VarNode>() && attr->value.dtype().is_int();
    return ((attr->attr_key == "thread_extent" && (n > 0 || grid)) ||
            (attr->attr_key == "resource_scope" && attr->node.as<IntImmNode>() && n == 1)) &&
           M300CanCoalesce(attr->body);
  }
  if (const auto *seq = stmt.as<SeqStmtNode>()) {
    for (const auto &child : seq->seq)
      if (!M300CanCoalesce(child)) return false;
    return true;
  }
  const auto *eval = stmt.as<EvaluateNode>();
  const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
  if (!call) return false;
  const auto &op = call->op;
  if (op.same_as(builtin::call_extern())) {
    const auto *name = call->args.empty() ? nullptr : call->args[0].as<StringImmNode>();
    if (!name) return false;
    const std::string s = name->value;
    if (s.rfind("tl::ascend::copy_gm_to_ub<", 0) != 0 &&
        s.rfind("tl::ascend::copy_ub_to_gm<", 0) != 0)
      return false;
  } else if (!(op.same_as(ascend_pipe_barrier()) || op.same_as(ascend_cast()) ||
               op.same_as(ascend_muls()) || op.same_as(ascend_adds()) || op.same_as(ascend_mul()) ||
               op.same_as(ascend_add()) || op.same_as(ascend_exp()) || op.same_as(ascend_div()))) {
    return false;
  }
  for (const PrimExpr &arg : call->args) {
    const auto *ptr = UBTypedPointer(arg);
    if (ptr && !ptr->args[1].as<VarNode>()) return false;
    bool safe = true;
    PostOrderVisit(arg, [&](const ObjectRef &node) {
      if (const auto *nested = node.as<CallNode>()) {
        if (!ptr || (nested != ptr && nested != ptr->args[0].as<CallNode>())) safe = false;
      }
      if (node.as<BufferLoadNode>()) safe = false;
      if (const auto *var = node.as<VarNode>())
        if (var->dtype.is_handle() && (!ptr || ptr->args[1].as<VarNode>() != var)) safe = false;
    });
    if (!safe) return false;
  }
  return true;
}

// Exact whole-row overlap only. The operand order is preserved even for
// multiplication; the second source may die while the first remains live.
// The caller checks first write, last read and the preceding full barrier.
inline std::pair<const VarNode *, const VarNode *> M300LastUse(
    const CallNode *call, const DenseUBBroadcast::Shapes &shapes,
    const DenseUBBroadcast::Operand &full) {
  if (!call) return {};
  const auto &a = call->args;
  const auto &op = call->op;
  bool unary = op.same_as(ascend_exp());
  bool scalar = op.same_as(ascend_muls());
  bool mul = op.same_as(ascend_mul());
  if (!(unary || scalar || mul || op.same_as(ascend_add()) || op.same_as(ascend_div())) ||
      a.size() != (unary ? 3 : 4))
    return {};
  const int64_t n = DenseUBBroadcast::Number(a.back());
  if (n <= 0 || n % 64 || n > 196352 / 4) return {};
  auto operand = [&](int i, int mask) -> const VarNode * {
    auto *var = DenseUBBroadcast::FloatBuffer(a[i], n, mask, full);
    return DenseUBBroadcast::Shape(shapes, var, 1, n) ? var : nullptr;
  };
  const auto *out = operand(0, 2);
  const auto *src = operand(1, 1);
  if (!out || !src || out == src) return {};
  if (scalar) {
    if (!a[2].as<FloatImmNode>() || a[2].dtype() != DataType::Float(32)) return {};
  } else if (!unary) {
    const auto *rhs = operand(2, 1);
    if (!rhs || out == rhs || src == rhs) return {};
    if (mul) src = rhs;
  }
  return {src, out};
}

}  // namespace tl
}  // namespace tvm
