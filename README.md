# RAGBench ⚡

A modular, lightweight benchmark toolkit for systematically comparing **chunking**, **embedding**, and **retrieval** strategies on Retrieval-Augmented Generation (RAG) datasets.

---

## 1. Bu Proje Ne Yapıyor? (What It Does)

**RAGBench**, RAG (Retrieval-Augmented Generation) sistemlerinde kullanılan farklı metin bölme (chunking) ve arama/erişim (retrieval) tekniklerini aynı veri seti üzerinde deterministik olarak karşılaştırır.

- **Chunking Stratejileri**: Fixed-size windowing, Recursive structural boundaries ve Sentence (cümle sınırlarını koruyan; `Dr.`, `vb.` gibi kısaltmalarda bölmez, overlap tam cümlelerden oluşur).
- **Retrieval Stratejileri**: Okapi BM25 keyword matching vs. Sparse TF-IDF cosine vs. Dense sentence-transformer embeddings vs. Hybrid RRF fusion.
- **Doğruluk ve Hız Metrikleri**: Recall@K, Precision@K, Hit@K, nDCG@K, MRR (Mean Reciprocal Rank), query latency (ms) ve isteğe bağlı answer generation evaluation hooks.

## 2. Neden Kullanılır? (Why Use It)

RAG performansı ve model halüsinasyonu yalnızca kullanılan LLM modeline bağlı değildir; **retrieval katmanındaki mühendislik kararları kritik fark yaratır**.

RAGBench sayesinde:
- Chunk boyutunun ve örtüşme oranının (overlap) retrieval doğruluğuna etkisini ölçebilirsiniz.
- BM25 anahtar kelime araması ile semantik vektör aramasının güçlü/zayıf kaldığı sorguları tespit edebilirsiniz.
- Harici bir SaaS bağımlılığı olmadan, yerel makinede veya CI pipeline'larında deterministik testler çalıştırabilirsiniz.

## 3. Nasıl Kurulur? (Installation)

### Gereksinimler
- Python 3.10+

### Kurulum

```bash
# Depoyu klonlayın
git clone https://github.com/your-username/ragbench.git
cd ragbench

# Temel kurulum (sıfır harici C bağımlılığı)
pip install -e .

# Test ve ek bağımlılıklarla birlikte kurulum
pip install -e ".[all]"
```

## 4. Nasıl Çalıştırılır? (Quick Start & Usage)

### CLI Üzerinden Hızlı Test

Depoda hazır bulunan örnek teknik dokümantasyon veri seti ile hemen çalıştırın:

```bash
ragbench --dataset examples/data/sample_tech_docs.json --chunkers fixed recursive --retrievers bm25 tfidf --k-values 1 3 5
```

`ragbench` betiği `PATH` üzerinde değilse aynı CLI `python -m ragbench` ile de çalışır.

Aynı strateji adı birden fazla verilirse (büyük/küçük harf fark etmez) yalnızca bir kez çalıştırılır.

#### Örnek Terminal Çıktısı (ASCII Table)

```text
========================================================================================
 RAGBench Evaluation Report: tech_knowledge_base
 Documents: 5 | Queries: 5
========================================================================================
Chunking     | Retrieval    | Chunks | R@1  | R@3  | R@5  | MRR    | nDCG@5  | Lat(ms)
--------------------------------------------------------------------------------------
fixed        | bm25         | 5      | 1.000 | 1.000 | 1.000 | 1.000  | 1.000   | 0.19   
fixed        | tfidf        | 5      | 1.000 | 1.000 | 1.000 | 1.000  | 1.000   | 0.03   
recursive    | bm25         | 5      | 1.000 | 1.000 | 1.000 | 1.000  | 1.000   | 0.21   
recursive    | tfidf        | 5      | 1.000 | 1.000 | 1.000 | 1.000  | 1.000   | 0.04   
========================================================================================
```

JSON formatında çıktı almak veya dosyaya kaydetmek için:

```bash
ragbench --dataset examples/data/sample_tech_docs.json --json --output report.json
```

Paylaşılabilir, tek dosyalık bir HTML karşılaştırma raporu için `--html` kullanın (satır içi CSS, JavaScript ve ağ erişimi yok; her metrik sütunundaki en iyi değer vurgulanır, gecikmede en düşük değer):

```bash
ragbench --dataset examples/data/sample_tech_docs.json --html report.html
```

Sonuçları elektronik tabloda ya da pandas ile incelemek için `--csv` düz bir tablo yazar: her strateji kombinasyonu için bir satır, her metrik ve her k için bir sütun (`recall@1`, `precision@3`, `ndcg@5`, `hit@5`, ardından `mrr`, `avg_latency_ms`, `answer_score`). `=`, `+`, `-` veya `@` ile başlayan metin hücrelerinin önüne tek tırnak konur, böylece elektronik tablo bunları formül olarak çalıştırmaz:

```bash
ragbench --dataset examples/data/sample_tech_docs.json --csv results.csv
```

Belgeleriniz tek bir JSON yerine bir klasörde `.txt`/`.md` dosyaları olarak duruyorsa `--dataset` yerine `--docs-dir` ile `--queries` verin: dosya adı (uzantısız) belge kimliği olur ve sorgular `queries.json` içinden okunur (liste ya da `{"queries": [...]}`; her sorgunun `relevant_doc_ids` alanı dosya adlarına karşılık gelmelidir). Kaynak olarak yalnızca `--dataset` ya da `--docs-dir` + `--queries` çifti verilebilir; karışık ya da eksik kullanım çıkış kodu 2 verir. Alt klasörler de taranır.

```bash
ragbench --docs-dir corpus/ --queries queries.json --chunkers recursive --retrievers bm25
```

`--json` yazdığı stdout'u yalnızca JSON olarak tutar ("Report saved" bildirimi stderr'e gider), bu yüzden doğrudan `jq`'ya yönlendirilebilir. Geçersiz seçenekler (bilinmeyen strateji, `--chunk-overlap >= --chunk-size`, yazılamayan `--output`) traceback yerine `Error: ...` mesajı ve çıkış kodu 1 verir; `--k-values`, `--chunk-size` ve `--rrf-k` pozitif, `--chunk-overlap` negatif olmayan tam sayı olmalıdır (çıkış kodu 2).

`--vector-model` ile istenen gömme modeli yüklenemezse (paket eksik, model adı yanlış, ağ yok) `vector` stratejisi TF-IDF'e döner; bu durum stderr'e `Warning: ...` olarak yazılır, JSON çıktısında `embedding_fallback` alanında görünür ve HTML raporunda gömme hücresi `(TF-IDF fallback)` ile işaretlenir.

`--reranker cross-encoder` için model adı verilmemişse ya da model yüklenemezse sıralama sözlüksel (lexical) reranker'a döner; bu da aynı şekilde stderr'e `Warning: ...` olarak yazılır, JSON çıktısında `reranker_fallback` alanında görünür ve HTML raporunda reranker hücresi `(lexical fallback)` ile işaretlenir.

---

### Python API Olarak Kullanım

```python
from ragbench import BenchmarkRunner, BenchmarkConfig
from ragbench.dataset import load_dataset_from_json
from ragbench.cli import format_ascii_table

# 1. Veri setini yükle
dataset = load_dataset_from_json("examples/data/sample_tech_docs.json")

# 2. Konfigürasyon tanımla
config = BenchmarkConfig(
    chunking_strategies=["fixed", "recursive"],
    retrieval_strategies=["bm25", "tfidf"],
    k_values=[1, 3, 5],
    chunk_size=300,
    chunk_overlap=40,
)

# 3. Benchmark'ı çalıştır
runner = BenchmarkRunner(config=config)
report = runner.run(dataset=dataset)

# 4. Sonuçları yazdır
print(format_ascii_table(report))
```

---

## Veri Seti Formatı (Dataset Schema)

Veri setinizi basit bir JSON dosyası olarak hazırlayabilirsiniz:

```json
{
  "name": "my_benchmark",
  "description": "My domain-specific RAG benchmark dataset",
  "documents": [
    {
      "id": "doc_1",
      "text": "Full text of document 1...",
      "metadata": {"category": "tech"}
    }
  ],
  "queries": [
    {
      "id": "q_1",
      "query": "What is the primary topic of document 1?",
      "relevant_doc_ids": ["doc_1"],
      "ground_truth_answer": "Expected answer for LLM evaluation hook"
    }
  ]
}
```

`relevant_doc_ids` içindeki her kimlik `documents` listesindeki bir belgeye karşılık gelmelidir; aksi halde yükleme `DatasetLoadError` ile durur. Her sorgunun en az bir `relevant_doc_ids` girdisi olmalıdır; boş ya da eksik olması da `DatasetLoadError` verir, çünkü böyle bir sorgu hiçbir stratejide isabet alamaz ve tüm ortalamaları sessizce düşürürdü. Belge dizininden yüklerken dizinde en az bir `.txt` veya `.md` dosyası bulunmalıdır.

---

## Mimari Özeti (Architecture)

```text
┌─────────────────────────────────────────────────────────────┐
│                       BenchmarkRunner                       │
├──────────────────────────────┬──────────────────────────────┤
│      Chunking Engine         │      Retrieval Engine        │
│  - FixedSizeChunker          │  - BM25Retriever             │
│  - RecursiveCharacterChunker │  - TFIDFVectorRetriever      │
│  - SentenceChunker           │  - HybridRetriever (RRF)       │
│                              │  - VectorRetriever (dense)   │
├──────────────────────────────┴──────────────────────────────┤
│                     Evaluation Engine                       │
│  - Recall@K, Precision@K, MRR, Query Latency (ms)           │
│  - Answer Hooks (ExactMatch, TokenOverlap F1)               │
└─────────────────────────────────────────────────────────────┘
```

---

## Testleri Çalıştırma

```bash
pytest --cov=ragbench --cov-report=term-missing
```

---

## Yol Haritası (Roadmap)

- [x] V1 — Dataset loader (JSON & Directory)
- [x] V1 — 2 Chunking strategy (`fixed`, `recursive`)
- [x] V2 — Sentence-aware chunking (`sentence`)
- [x] V1 — BM25 (Okapi & pure-Python fallback)
- [x] V1 — Vector retrieval (TF-IDF cosine & SentenceTransformers)
- [x] V1 — Evaluation metrics (Recall@K, Precision@K, MRR, Latency)
- [x] V2 — Rank-aware metrics (nDCG@K, Hit@K)
- [x] V1 — Answer evaluation hook (Token overlap / Exact match)
- [x] V1 — CLI & ASCII report generator
- [x] V2 — Hybrid retrieval (RRF / Reciprocal Rank Fusion)
- [x] V2 — Cross-encoder reranking integration (CrossEncoder & Lexical fallback)
- [x] V2 — Multi-embedding model comparisons

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında dağıtılmaktadır.
