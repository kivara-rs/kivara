export interface FileOutcome {
  path: string;
  /** "indexed" | "deduplicated" | "failed" */
  status: string;
  chunks?: number;
  reason?: string;
}

export interface AddSummary {
  indexed: number;
  deduplicated: number;
  failed: number;
  vectorsPersisted: number;
  files: FileOutcome[];
}

export interface SearchHit {
  document: string;
  hierarchy: string;
  score: number;
  /** "hybrid" | "lexical" | "vector" | "graph" */
  source: string;
  seq: number;
  chunkId: number;
  content: string;
}

export interface Stats {
  documents: number;
  chunks: number;
  embeddings: number;
  entities: number;
  totalChars: number;
  schemaVersion: number;
  fileBytes?: number;
}

/**
 * A single-file Kivara index. Every heavy operation runs on the libuv worker
 * pool and returns a Promise, so event loops never block.
 */
export declare class Kivara {
  /**
   * Opens (or creates) a `.kiv` file.
   *
   * @param path path to the .kiv file
   * @param model "hashing" (default, offline & deterministic) or "onnx"
   */
  constructor(path: string, model?: "hashing" | "onnx");

  /** Ingests a file or directory (chunk + embed + knowledge-graph links). */
  add(path: string, recursive?: boolean, collection?: string): Promise<AddSummary>;

  /** Hybrid (BM25 + HNSW, RRF-fused, graph-boosted) search. */
  query(query: string, topK?: number, collection?: string): Promise<SearchHit[]>;

  /** Aggregate index statistics, optionally scoped to one collection. */
  stats(collection?: string): Stats;

  /** Deletes a document and all derived artifacts. */
  delete(path: string): Promise<boolean>;

  /** Persists the HNSW graph into the .kiv file. */
  saveIndex(): Promise<number>;
}

/** Provider names shared with the CLI provider matrix. */
export declare function providerMatrix(): string[];

/** Scan untrusted text for prompt injection and invisible control characters. */
export declare function securityScan(text: string): string;
