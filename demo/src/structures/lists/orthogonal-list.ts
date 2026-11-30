/**
 * OrthogonalList — SparseMatrix under a distinct serialization tag. Registered
 * separately because the name is part of the public API, and because the name is
 * misleading: there are no per-row/per-column linked chains in this library.
 */
import { OrthogonalList } from "@ds/lists/index.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  seedSparseMatrix,
  sparseDeriveState,
  sparseMatrixMethods,
  sparseMatrixStatics,
  sparseTags,
  sparseVisualizer,
} from "./sparse-matrix.ts";

export const orthogonalList = defineStructure<OrthogonalList>({
  meta: {
    id: "orthogonal-list",
    name: "OrthogonalList",
    module: "lists",
    phase: 1,
    family: "Sparse matrix (serialization alias)",
    summary:
      "SparseMatrix under a different serialization tag, named for the classic orthogonal-list representation but implemented as a single dictionary of keys.",
    useCases:
      "OrthogonalList is here for name compatibility with the textbook orthogonal-list structure, where each row and column is its own linked chain and a cell sits at the crossing point. This library does not implement that layout: it is a tag-only subclass of SparseMatrix, so cell access is expected O(1) through a hash map while row(i) and column(j) remain O(nnz) scans that sort their matches. Reach for it when an API, fixture or lesson expects the OrthogonalList name or its serialization tag; reach for SparseMatrix when you simply want the behaviour, and for a CSR-style structure if you need repeated O(k) row walks. The practical trade-off against the textbook layout is that per-row iteration is much slower here, but per-cell mutation and memory for a very sparse matrix are simpler and cheaper. transpose()/multiply() preserve the subclass, so products and transposes stay OrthogonalList.",
    complexity: [
      { operation: "get / set / has / delete", bound: "O(1) expected", note: "identical to SparseMatrix" },
      { operation: "row / column", bound: "O(nnz + k log k)", note: "no orthogonal chains; full scan + sort" },
      { operation: "entries", bound: "O(nnz log nnz)" },
      { operation: "transpose", bound: "O(nnz log nnz)", note: "result is an OrthogonalList" },
      { operation: "multiply", bound: "O(nnz_A + nnz_B + Σ a_k·b_k)", note: "plus entry sorts" },
      { operation: "serialize", bound: "O(nnz log nnz)", note: "tagged \"OrthogonalList\"" },
      { operation: "validate", bound: "O(nnz)" },
      { operation: "clear", bound: "O(1)" },
    ],
    caveats: [
      "The name promises orthogonal row/column chains; the implementation has none — row(i) and column(j) are O(nnz) scans, not O(k) chain walks.",
      "Implementation-identical to SparseMatrix apart from the \"OrthogonalList\" serialization tag.",
      "deserialize() accepts all three matrix tags, so a record tagged SparseMatrix loads into an OrthogonalList.",
      "transpose() and multiply() preserve the subclass through createMatrix(), so results stay OrthogonalList.",
      "Explicit zeros are stored entries: set(r, c, 0) counts toward nnz and is not the same as an unset cell.",
    ],
    tags: [...sparseTags, "orthogonal list", "alias", "row column"],
    state: "plain",
  },

  factory: {
    create: () => seedSparseMatrix(new OrthogonalList(6, 6)),
    initialState:
      "Same 6×6 seed as SparseMatrix — six stored cells including an explicit zero — serialized with the \"OrthogonalList\" tag.",
  },

  methods: sparseMatrixMethods<OrthogonalList>(),
  statics: sparseMatrixStatics("OrthogonalList", (json) => OrthogonalList.deserialize(json)),

  visualizer: sparseVisualizer<OrthogonalList>(),
  deriveState: sparseDeriveState,
});
