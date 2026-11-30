/**
 * GeneralizedList — SparseMatrix under a distinct serialization tag. Registered
 * separately because the name is part of the public API, but it adds no methods.
 */
import { GeneralizedList } from "@ds/lists/index.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  seedSparseMatrix,
  sparseDeriveState,
  sparseMatrixMethods,
  sparseMatrixStatics,
  sparseTags,
  sparseVisualizer,
} from "./sparse-matrix.ts";

export const generalizedList = defineStructure<GeneralizedList>({
  meta: {
    id: "generalized-list",
    name: "GeneralizedList",
    module: "lists",
    phase: 1,
    family: "Sparse matrix (serialization alias)",
    summary:
      "SparseMatrix under a different serialization tag: same dictionary-of-keys store, O(1) expected per-cell access, and no list-of-lists layout despite the name.",
    useCases:
      "GeneralizedList exists for API and interchange compatibility: code that models a sparse matrix as a \"generalized list\" can name the type it expects, and a serialized record carries a distinct type tag so a reader can tell the two apart. In behaviour it is exactly SparseMatrix — one hash map from \"row:column\" to a number, with get/set/has/delete in expected O(1) and row/column in O(nnz). Choose it over SparseMatrix only when the tag or the name matters (wire formats, fixtures, teaching material that uses the classic terminology); otherwise the parent type is the honest choice, because there is no separate representation to benefit from. Both classes support the same operations, and transpose()/multiply() preserve whichever subclass you started from. If you were expecting a recursive list-of-lists with nested sublists, this is not it: values are plain numbers and nesting does not exist.",
    complexity: [
      { operation: "get / set / has / delete", bound: "O(1) expected", note: "identical to SparseMatrix" },
      { operation: "row / column", bound: "O(nnz + k log k)", note: "still a full scan; no per-row chains" },
      { operation: "entries", bound: "O(nnz log nnz)" },
      { operation: "transpose", bound: "O(nnz log nnz)", note: "result is a GeneralizedList" },
      { operation: "multiply", bound: "O(nnz_A + nnz_B + Σ a_k·b_k)", note: "plus entry sorts" },
      { operation: "serialize", bound: "O(nnz log nnz)", note: "tagged \"GeneralizedList\"" },
      { operation: "validate", bound: "O(nnz)" },
      { operation: "clear", bound: "O(1)" },
    ],
    caveats: [
      "Implementation-identical to SparseMatrix: the only difference is the \"GeneralizedList\" type tag in serialize().",
      "Despite the name there is no list-of-lists representation and no nesting — values are plain numbers.",
      "row(i) and column(j) are O(nnz) full scans, not O(k) walks down per-row chains.",
      "deserialize() accepts all three matrix tags (SparseMatrix, GeneralizedList, OrthogonalList), so cross-tag records load without complaint.",
      "transpose() and multiply() preserve the subclass through createMatrix(), so a result stays a GeneralizedList.",
    ],
    tags: [...sparseTags, "generalized list", "alias"],
    state: "plain",
  },

  factory: {
    create: () => seedSparseMatrix(new GeneralizedList(6, 6)),
    initialState:
      "Same 6×6 seed as SparseMatrix — six stored cells including an explicit zero — but serialized with the \"GeneralizedList\" tag.",
  },

  methods: sparseMatrixMethods<GeneralizedList>(),
  statics: sparseMatrixStatics("GeneralizedList", (json) => GeneralizedList.deserialize(json)),

  visualizer: sparseVisualizer<GeneralizedList>(),
  deriveState: sparseDeriveState,
});
