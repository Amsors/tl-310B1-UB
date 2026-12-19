// Licensed under the MIT License.

#pragma once

#include <tvm/tir/builtin.h>
#include <tvm/tir/stmt_functor.h>

#include <functional>
#include <unordered_map>

#include "../../op/ascend.h"

namespace tvm {
namespace tl {

// Pointer tags are evaluated expressions in TIR. Do not accept an arbitrary
// expression with the expected dtype hiding a read of another allocation.
inline const CallNode *UBTypedPointer(const PrimExpr &arg) {
  const auto *ptr = arg.as<CallNode>();
  if (!ptr || !ptr->op.same_as(builtin::tvm_access_ptr()) || ptr->args.size() != 5) return nullptr;
  const auto *tag = ptr->args[0].as<CallNode>();
  static const Op &annotation = Op::Get("tir.type_annotation");
  return tag && tag->op.same_as(annotation) && tag->args.empty() ? ptr : nullptr;
}

// Shared pre-placement proof for splitting and eliminating dense broadcasts.
// Address assignment and checks on the final byte ranges stay in the planner.
struct DenseUBBroadcast {
  using Shapes = Map<Var, Array<PrimExpr>>;
  using Operand = std::function<const VarNode *(const PrimExpr &, int64_t, int)>;
  using Scratch = std::unordered_map<const VarNode *, int64_t>;

  const VarNode *dst{nullptr};
  const VarNode *src{nullptr};
  const VarNode *tmp{nullptr};
  int axis{0};
  int64_t rows{0}, cols{0};

  static int64_t Number(const PrimExpr &arg) {
    auto imm = arg.as<IntImmNode>();
    return imm ? imm->value : -1;
  }

  static bool Shape(const Shapes &shapes, const VarNode *var, int64_t m, int64_t n) {
    if (!var) return false;
    auto shape = shapes.Get(GetRef<Var>(var));
    if (!shape.defined()) return false;
    const auto &s = shape.value();
    return s.size() == 4 && Number(s[0]) == m && Number(s[1]) == n && Number(s[2]) == m &&
           Number(s[3]) == n;
  }

  static const VarNode *FloatBuffer(const PrimExpr &arg, int64_t n, int mask, const Operand &full) {
    const auto *ptr = UBTypedPointer(arg);
    if (!ptr || ptr->args[0].dtype() != DataType::Float(32)) return nullptr;
    return full(arg, n, mask);
  }

  bool Match(const CallNode *call, const Shapes &shapes, const Scratch &scratch,
             const Operand &full) {
    const auto &a = call->args;
    if (!call->op.same_as(ascend_broadcast()) || a.size() != 9 || Number(a[4]) != 2) return false;
    const auto *tag = a[0].as<StringImmNode>();
    if (!tag) return false;
    axis = tag->value == "Broadcast<float, 2, 1, false>";
    if (!axis && tag->value != "Broadcast<float, 2, 0, false>") return false;
    rows = Number(a[5]);
    cols = Number(a[6]);
    const int64_t length = axis ? rows : cols;
    if (rows <= 1 || cols <= 1 || cols % 8 || length % 8 || rows > 196352 / 4 / cols ||
        Number(a[7]) != (axis ? rows : 1) || Number(a[8]) != (axis ? 1 : cols))
      return false;
    dst = FloatBuffer(a[1], rows * cols, 2, full);
    src = FloatBuffer(a[2], length, 1, full);
    if (dst == src || !Shape(shapes, dst, rows, cols) ||
        !(Shape(shapes, src, 1, length) || Shape(shapes, src, length, 1)))
      return false;
    const auto *ptr = UBTypedPointer(a[3]);
    if (!ptr || ptr->args[0].dtype() != DataType::UInt(8) || Number(ptr->args[2]) != 0 ||
        Number(ptr->args[4]) != 2)
      return false;
    tmp = ptr->args[1].as<VarNode>();
    const int64_t bytes = Number(ptr->args[3]);
    return scratch.count(tmp) && tmp != dst && tmp != src && bytes > 0 &&
           bytes <= scratch.at(tmp) && Shape(shapes, tmp, 1, scratch.at(tmp));
  }
};

}  // namespace tl
}  // namespace tvm
