# Báo cáo học tập tuần 5 — Truy xuất, hỏi đáp, mô hình chủ đề và sinh văn bản

**Chương trình:** AI Engineering from Scratch — Phase 05: NLP — Foundations to Advanced  
**Phạm vi:** Bài 13–16: Question Answering, Information Retrieval and Search, Topic Modeling, Text Generation Before Transformers  
**Ngày thực hiện và kiểm tra:** 14/11/2026  
**Môi trường:** Python 3.12.10, NumPy 2.5.4; kernel Python trong môi trường ảo của repo. PyTorch 2.14.1+cpu có trong môi trường nhưng bốn notebook này không cần torch.

## 1. Mục tiêu và phạm vi

Tuần trước kết thúc ở việc sinh chuỗi và đánh giá đầu ra: Seq2Seq, attention, dịch máy, tóm tắt. Tuần này chuyển sang một chuỗi bài toán gần với hệ thống thực tế hơn:

1. **Tìm tài liệu** — Information Retrieval: BM25, dense retrieval, fusion và reranking.
2. **Trả lời câu hỏi** — Question Answering: retriever + reader + cơ chế từ chối.
3. **Khám phá chủ đề** — Topic Modeling: LDA, NMF, cluster + c-TF-IDF.
4. **Sinh văn bản** — N-gram language model: smoothing, perplexity, sampling/greedy/beam.

Bốn bài nối thành một pipeline nhận thức: retrieval lấy bằng chứng, QA đọc bằng chứng, topic modeling tóm tắt cả collection, còn n-gram LM cung cấp baseline sinh chuỗi trước khi có neural LM. Mỗi notebook tự chứa phần lý thuyết, chạy code tham khảo, tự cài thuật toán, thực nghiệm, probe và kiểm tra.

| Bài | Notebook | Tài liệu | Trọng tâm |
|---|---|---|---|
| 13 | [13-question-answering.ipynb](../phases/05-nlp-foundations-to-advanced/13-question-answering/notebook/13-question-answering.ipynb) | [Question Answering](../phases/05-nlp-foundations-to-advanced/13-question-answering/docs/en.md) | TF-IDF retriever, span reader, support gate, EM/F1, refusal |
| 14 | [14-information-retrieval-search.ipynb](../phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/notebook/14-information-retrieval-search.ipynb) | [Information Retrieval](../phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/docs/en.md) | BM25, PPMI-SVD, RRF, rerank, Hit@1/MRR/Recall@3/nDCG@5 |
| 15 | [15-topic-modeling.ipynb](../phases/05-nlp-foundations-to-advanced/15-topic-modeling/notebook/15-topic-modeling.ipynb) | [Topic Modeling](../phases/05-nlp-foundations-to-advanced/15-topic-modeling/docs/en.md) | Gibbs LDA, NMF, cluster + c-TF-IDF, coherence/diversity/purity |
| 16 | [16-text-generation-pre-transformer.ipynb](../phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/notebook/16-text-generation-pre-transformer.ipynb) | [N-gram LM](../phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/docs/en.md) | Laplace, Kneser-Ney, perplexity, OOV, sampling/greedy/beam |

Cả bốn notebook đã được chạy lại từ kernel mới và lưu output. Không có cell lỗi, không tải model, không gọi API, không dùng dữ liệu ngoài. Tổng cộng **66 nhóm kiểm tra** chạy thành công: 15 + 16 + 17 + 18.

## 2. Bài 13 — Question Answering

### 2.1. Ba kiến trúc QA

**Extractive QA** nhận câu hỏi và một passage đã biết chứa đáp án, rồi dự đoán vị trí start/end của span trả lời. Cách này không bịa được ngoài passage, nhưng có một hệ quả quan trọng: nó luôn trả một span, kể cả khi passage không chứa đáp án. SQuAD là benchmark tiêu biểu; EM và token F1 là hai metric cổ điển.

**Open-domain QA / RAG** bỏ giả định “đã biết passage”. Một retriever chọn top-k passage từ corpus, sau đó reader trả lời trên các passage đó. Kiến trúc này tách lỗi retrieval khỏi lỗi reading: nếu passage vàng không nằm trong top-k, reader giỏi đến đâu cũng không thể trả lời đúng. Đây là lý do phải đo retrieval recall trước khi đo EM/F1.

**Generative / closed-book QA** để mô hình trả lời từ tham số đã học. Mạnh với kiến thức phổ biến, yếu với dữ kiện hiếm, mới hoặc riêng tư, và có thể sinh câu trả lời không được bằng chứng nào hỗ trợ. Trong thực tế 2026, hệ thống thường là hybrid: retrieval + reader/generator có grounding.

Notebook xây dựng một **open-domain QA toy** với ba tầng: TF-IDF retriever, rule-based span reader, và lexical support gate.

### 2.2. Retriever, reader và support gate

Tokenizer dùng regex chữ/số, lowercase. TF-IDF có IDF làm trơn:

$$
idf(t)=\log\frac{1+N}{1+df(t)}+1,
$$

và vector được chuẩn hóa L2. Retriever xếp hạng passage theo cosine giữa vector câu hỏi và vector passage.

Reader duyệt các span tối đa 6 token, chỉ trong một câu, không cắt qua dấu `.` `!` `?`, và không tách số có dấu phẩy như `100,000`. Điểm của một span là tổ hợp:

- mức khớp token câu hỏi trong câu chứa span;
- “purity” theo loại câu hỏi: `when` ưu tiên tháng/năm/ngày, `how many` ưu tiên số, `who` ưu tiên tên;
- độ dài span (span ngắn được ưu tiên nhẹ);
- biên token (không bắt đầu/kết thúc bằng stopword);
- khoảng cách tới token câu hỏi gần nhất;
- mức trùng của span với câu hỏi (phạt span lặp lại quá nhiều từ câu hỏi);
- bonus “completeness” cho ngày/tháng/năm hoặc số có đơn vị.

Support gate tính tỷ lệ token nội dung của câu hỏi (bỏ stopword và wh-word) khớp hình thái với passage:

$$
support(q,p)=\frac{|\{t\in content(q): \exists d\in p,\; morph(t,d)\}|}{|content(q)|}.
$$

Nếu `support < 0.8`, hệ thống từ chối. Đây là phép kiểm tra bề mặt, **không phải** entailment, NLI hay kiểm chứng ngữ nghĩa.

### 2.3. Thiết kế thực nghiệm

Corpus gồm 8 passage tự soạn về iPhone, Android, SQuAD, RAG, Orion Lab, Mira/Vega Lab, Python và Transformer. Bộ test có:

- **11 câu answerable** — passage vàng và đáp án vàng viết tay;
- **3 câu unanswerable** — hỏi thông tin không có trong corpus;
- **3 câu paraphrase** — dùng từ khác passage để kiểm tra support gate.

Ngưỡng 0.8 được cố định trước khi xem kết quả, không tune trên test. Đây là bộ kiểm tra hành vi, không phải SQuAD hay benchmark chuẩn.

### 2.4. Kết quả

| Nhóm | Số câu | Kết quả tại ngưỡng 0.80 |
|---|---:|---|
| Answerable | 11 | recall@1 11/11; EM 1.000; F1 1.000 |
| Unanswerable | 3 | từ chối 3/3 |
| Paraphrase | 3 | từ chối 3/3; support lần lượt 0.67, 0.60, 0.33 |

Threshold sweep:

| Ngưỡng | Answerable chấp nhận | Unanswerable bị từ chối | Paraphrase chấp nhận |
|---:|---:|---:|---:|
| 1.00 | 10/11 | 3/3 | 0/3 |
| 0.80 | 11/11 | 3/3 | 0/3 |
| 0.70 | 11/11 | 3/3 | 0/3 |
| 0.67 | 11/11 | 3/3 | 0/3 |
| 0.60 | 11/11 | 1/3 | 2/3 |

EM/F1 trên cùng đáp án vàng `June 29, 2007`:

| Dự đoán | EM | F1 |
|---|---:|---:|
| `June 29, 2007` | 1 | 1.000 |
| `June 29th, 2007` | 0 | 0.667 |
| `29 June 2007` | 0 | 1.000 |
| `2007` | 0 | 0.500 |

### 2.5. Phân tích

Điểm EM/F1 bằng 1.0 trên 11 câu answerable **không** chứng minh hệ thống QA tốt. Bộ dữ liệu được viết để câu hỏi và passage chia sẻ nhiều token, đáp án ngắn và nằm gọn trong một câu; reader theo luật được thiết kế đúng cho dạng này. Đây là kiểm tra cơ chế, không phải năng lực ngôn ngữ tổng quát.

Support gate là điểm yếu rõ nhất. Ba câu paraphrase bị từ chối vì dùng `appear` thay `released`, `co-founder` thay `announced`, `arrive` thay `released`. Hạ ngưỡng xuống 0.60 cứu được 2/3 paraphrase nhưng chỉ còn từ chối 1/3 câu unanswerable. Đây là đánh đổi **false refusal** và **false confidence**: không có ngưỡng nào giải quyết cả hai nếu tín hiệu chỉ là trùng token.

Câu multi-hop “Did the lab that tested the warehouse robot receive the grant Mira approved?” có support 0.62 và bị từ chối. Retriever chọn passage `mira`, nhưng câu trả lời cần ghép `orion` + `mira`. Hệ một-hop không xử lý được multi-hop chỉ bằng cách tăng top-k nếu reader không có bước tổng hợp.

Khi gọi reader trực tiếp trên câu hỏi unanswerable, reader vẫn trả `Tuesday` với score 0.703 và support 0.67. Vì vậy **reader luôn phải đi kèm gate/abstention**; bản thân span score không phải xác suất đúng.

Code tham khảo còn cho thấy một lỗi retrieval rất cụ thể: với câu hỏi “When was the first iPhone released?”, toy lexical retriever xếp “The first iPod was released in 2001.” điểm **2.353**, trên passage iPhone điểm **2.000**. Nguyên nhân là các token chung `the`, `first`, `released` chiếm trọng lượng lớn hơn token phân biệt `iPhone`/`iPod`. Đây là minh họa trực tiếp cho giới hạn của lexical retrieval và là động lực cho bài 14.

### 2.6. Giới hạn

- Reader là luật, không học; không có khả năng hiểu paraphrase hoặc suy luận.
- Support gate chỉ so token hình thái; không phát hiện phủ định, đảo quan hệ, hay thực thể bị thay.
- Chỉ có 3 câu paraphrase và 3 câu unanswerable; không đủ để ước lượng precision/recall của refusal.
- Không chạy RoBERTa-SQuAD, RAGAS, LLM reader hay benchmark SQuAD.
- Không đo citation accuracy hay faithfulness; mới đo EM/F1/recall/refusal.

## 3. Bài 14 — Information Retrieval and Search

### 3.1. BM25

BM25 chấm điểm document theo term frequency bão hòa, IDF và độ dài:

$$
score(q,d)=\sum_{t\in q} IDF(t)\frac{f_{t,d}(k_1+1)}{f_{t,d}+k_1(1-b+b\,|d|/avgdl)}.
$$

Trong notebook: `k1=1.5`, `b=0.75`, IDF dạng `log(1 + (N - df + 0.5)/(df + 0.5))`. BM25 rất mạnh với tên riêng, mã lỗi, số hiệu, exact phrase; yếu khi query và document không chia sẻ token.

### 3.2. Dense retrieval bằng PPMI-SVD

Notebook không dùng neural bi-encoder. Thay vào đó, nó xây một **stand-in**:

1. Tokenize, bỏ stopword.
2. Đếm co-occurrence trong window 4 trên 24 document + 16 câu background.
3. Tính PMI, clip phần âm để được PPMI.
4. SVD 40 chiều; vector từ là `U[:, :k] * sqrt(S[:k])`, chuẩn hóa L2.
5. Vector document là trung bình vector từ, chuẩn hóa L2; similarity là dot product.

PPMI-SVD học quan hệ phân bố từ corpus nhỏ, không học cặp query–document. Vì vậy nó có thể rất mạnh trên vài query và rất yếu trên query khác. Đây là minh họa cơ chế semantic matching, **không phải** all-MiniLM, DPR hay một dense retriever hiện đại.

### 3.3. RRF và reranker

Reciprocal Rank Fusion chỉ dùng thứ hạng:

$$
RRF(d)=\sum_{r\in\{sparse,dense\}}\frac{1}{k+rank_r(d)},\qquad k=60.
$$

Reranker trong notebook là hàm từ vựng, không phải cross-encoder:

$$
score_{rerank}(q,d)=0.50\cdot overlap+0.25\cdot prox+0.15\cdot exact+0.10\cdot prior_{RRF}.
$$

`prior_RRF` giữ thứ tự fusion khi mọi feature từ vựng bằng 0. Nếu bỏ prior, các document không khớp token sẽ tie ở 0 và thứ tự bị quyết định bởi doc id — một “cải thiện” giả. Đây là chi tiết thiết kế quan trọng.

### 3.4. Metric

- **Hit@1:** tỷ lệ query có document chính ở hạng 1.
- **MRR:** trung bình $1/rank$ của document chính.
- **Recall@3:** tỷ lệ query có document chính trong top-3.
- **nDCG@5:** gain $2^{rel}-1$, chuẩn hóa theo thứ tự lý tưởng; relevance 2/1/0.

### 3.5. Thiết kế và kết quả

Corpus: 24 document + 16 background sentence; vocabulary 163; LSA 40 chiều. 12 query, trong đó 11 query có từ khớp trực tiếp và 1 query pháp lý cố ý paraphrase: “what happens if someone lies to get money” cho statute “Section 420 ... cheating and dishonest inducement”.

| Phương pháp | Hit@1 | MRR | Recall@3 | nDCG@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.917 | 0.917 | 0.917 | 0.933 |
| LSA (PPMI-SVD) | 0.833 | 0.896 | 0.917 | 0.959 |
| RRF | 0.917 | 0.938 | 0.917 | 0.976 |
| RRF + rerank | 0.917 | 0.938 | 0.917 | 0.976 |

Query pháp lý, top-6:

| Phương pháp | Top-6 (score, doc) |
|---|---|
| BM25 | (4.645, D03), (2.390, D02) — D01 không có trong danh sách |
| LSA | (0.451, D03), (0.147, D02), (0.106, D04), (0.045, D01), ... |
| RRF | (0.0328, D03), (0.0323, D02), (0.0159, D04), (0.0156, D01), ... |
| RRF + rerank | (0.1833, D03), (0.0984, D02), (0.0484, D04), (0.0477, D01), ... |

### 3.6. Phân tích

RRF là phương pháp tốt nhất theo nDCG@5 (0.976) và MRR (0.938). Nó lấy D03/D02 từ BM25 và D01 từ dense, nên D01 vào top-4 dù BM25 bỏ sót hoàn toàn. Đây là lợi ích thật của fusion: hai ranking sai theo hai kiểu khác nhau.

Tuy nhiên RRF + rerank **không cải thiện** metric trên bộ này. Reranker từ vựng không tạo được tín hiệu cho D01 vì query không có token nào khớp “cheating”, “dishonest” hay “inducement”; D01 vẫn ở hạng 4. Kết quả này quan trọng hơn một con số tăng giả tạo: reranker từ vựng không thay thế được semantic matching. Muốn cải thiện cần cross-encoder thật, query expansion hoặc dense encoder tốt hơn.

LSA thắng nDCG@5 (0.959) nhưng thua Hit@1 (0.833) vì một query SQuAD có document chính ở hạng 2. BM25 thắng Hit@1 ngang RRF nhưng nDCG thấp hơn vì xếp các document relevance 1 lên trước document relevance 2 ở một số query.

Các probe cho thấy BM25 không lọc stopword: query `the and of` vẫn trả D01 (4.337), D23 (2.139), D20 (1.945) vì IDF của stopword dương. Dense bỏ stopword nên query này rỗng. Query OOV `zzzz qqqq` làm BM25 rỗng. Đây là lý do cần chuẩn hóa query và xử lý OOV riêng, không chỉ dựa vào IDF.

nDCG perfect = 1.0; đảo document relevance 2 xuống hạng 2 còn 0.797. nDCG nhạy với thứ tự trong top-k, không chỉ “có document trong top-k”.

Code tham khảo dùng “fake-dense” chỉ để minh họa shape: nó cho D01 điểm 0.000 và D03 0.176, tức không phải dense thật. RRF vẫn đưa D01 lên thứ ba nhờ rank fusion, nhưng đó là kết quả của danh sách dense có nhiều tie 0, không phải bằng chứng dense hiểu ngữ nghĩa. Phần tự viết thay bằng PPMI-SVD để có tín hiệu semantic thật hơn, dù vẫn là stand-in.

### 3.7. Giới hạn

- Corpus 24 document + 16 background câu; quá nhỏ để kết luận về IR production.
- Chỉ có một query paraphrase; không đủ để đo độ bền semantic.
- PPMI-SVD không phải neural encoder; không có training query–document.
- Reranker là hàm từ vựng, không phải cross-encoder.
- Không chạy FAISS, BEIR, SPLADE, ColBERT hay sentence-transformers.
- Không có confidence interval hay kiểm định thống kê; metric chênh lệch nhỏ có thể do một query.

## 4. Bài 15 — Topic Modeling

### 4.1. LDA và collapsed Gibbs

LDA giả định mỗi document là hỗn hợp topic, mỗi topic là phân phối trên từ. Với $K$ topic, $\alpha$ cho document–topic, $\beta$ cho topic–word, collapsed Gibbs cập nhật topic của token $w_i$ theo:

$$
P(z_i=k\mid z_{-i},w)\propto
(n_{d,k}+\alpha)\,
\frac{n_{k,w}+\beta}{n_k+V\beta}.
$$

Sau khi lấy mẫu, `doc_topic` là phân phối topic của từng document; `topic_word` là phân phối từ của từng topic. Cả hai hàng đều chuẩn hóa về 1. LDA cho **mixed membership**: một document có thể thuộc nhiều topic với trọng số khác nhau.

### 4.2. NMF và cluster + c-TF-IDF

NMF phân rã ma trận TF-IDF $X\approx WH$ với $W,H\ge 0$, cập nhật nhân:

$$
H\leftarrow H\frac{W^\top X}{W^\top WH},\qquad
W\leftarrow W\frac{XH^\top}{WHH^\top}.
$$

Notebook thêm floor `1e-9` sau mỗi cập nhật để tránh component chết và chia cho 0.

Pipeline cluster: TF-IDF → LSA 3 chiều → k-means++ → c-TF-IDF cho từng cluster. Đây là **mini stand-in** cho BERTopic, không dùng BERT/UMAP/HDBSCAN. Một document chỉ thuộc một cluster, không có nhãn -1. Vì vậy nó không thể biểu diễn outlier hay mixed membership.

### 4.3. Đánh giá

- **NPMI coherence:** PMI chuẩn hóa của các cặp top-word trong sliding window; cao hơn tốt hơn.
- **Diversity:** tỷ lệ từ duy nhất trên tổng top-word; cao hơn tốt hơn.
- **Purity:** accuracy sau khi ánh xạ one-to-one cluster → nhãn thật, chỉ tính trên 33 document có nhãn:

$$
purity=\max_{\pi}\frac{1}{N}\sum_i \mathbf{1}[\pi(pred_i)=true_i].
$$

Purity cao có thể đạt được bằng cách tăng K; vì vậy phải đọc cùng coherence và số topic.

### 4.4. Thiết kế và kết quả

Corpus: 34 document tự soạn — 10 finance, 10 AI, 10 politics, 3 mixed, 1 outlier thời tiết. Vocabulary 151, 207 token. K=3, LDA 300 Gibbs sweep, NMF 300 vòng, cluster LSA 3 chiều.

| Phương pháp | Coherence | Diversity | Purity |
|---|---:|---:|---:|
| LDA | -0.497 | 1.000 | 0.970 |
| NMF | -0.289 | 1.000 | 0.909 |
| Cluster + c-TF-IDF | -0.507 | 1.000 | 0.879 |

Topic tiêu biểu:

- **LDA:** finance quanh `bank, inflation, investors, rates, stock, bonds, central`; politics quanh `bill, approved, debated, government, housing, passed, plan, public, senate, tax`; AI quanh `model, language, learning, answers, models, neural, researchers, trained, agent`.
- **NMF:** topic AI quanh `model, language, answers, neural, researchers, uses, generates, code, questions, ground`; finance quanh `bank, inflation, central, rates, investors, stock, market, bonds`; politics quanh `bill, housing, governor, vetoed, public, approved, passed, tax, senate, healthcare`.
- **Cluster:** finance quanh `bank, inflation, investors, rates, stock, bonds, central, learning`; AI quanh `model, language, answers, neural, researchers, attention, benchmarks, chatbot, code, coding`; politics quanh `bill, approved, housing, passed, plan, public, tax, announced, budget, businesses`.

K sweep:

| K | Coherence | Diversity |
|---:|---:|---:|
| 2 | -0.654 | 1.000 |
| 3 | -0.511 | 1.000 |
| 4 | -0.526 | 1.000 |
| 5 | -0.547 | 1.000 |

Seed stability (K=3):

| Seed | Coherence | Purity |
|---:|---:|---:|
| 0 | -0.574 | 0.788 |
| 1 | -0.473 | 0.970 |
| 7 | -0.543 | 0.879 |
| 42 | -0.497 | 0.970 |

### 4.5. Phân tích

LDA đạt purity cao nhất (0.970) và topic dễ đọc. NMF có coherence cao nhất (-0.289) nhưng purity thấp hơn (0.909). Cluster pipeline thấp nhất cả hai (coherence -0.507, purity 0.879), nhưng vẫn tách được ba nhóm chính. Không có phương pháp nào thắng mọi metric.

Coherence âm trên toàn bộ là do corpus 34 document quá nhỏ và NPMI tính trên sliding window; top-word của các topic có thể xuất hiện nhưng ít cùng window. Coherence âm **không** có nghĩa topic vô nghĩa; nó có nghĩa metric này không đủ dữ liệu để đánh giá. Cần đọc top-word và human judgment.

K sweep đạt cực đại tại K=3 (-0.511), đúng số nhóm thật. Nhưng K=4 chỉ kém 0.015, và K=2 kém 0.143. Trên corpus nhỏ, đường cong K không đủ sắc để chọn K tự động.

Seed stability là cảnh báo lớn: seed 0 chỉ đạt purity 0.788, trong khi seed 1 và 42 đạt 0.970. Một lần chạy LDA không đủ kết luận. Cần chạy nhiều seed, chọn theo coherence/purity trên validation hoặc dùng posterior trung bình.

Outlier “the weather was sunny and warm all weekend” bị LDA gán vào topic politics với xác suất 0.962, cluster gán nhãn 0, NMF cho trọng số gần đều `[0.317, 0.286, 0.396]`. Không có nhãn -1. Đây là khác biệt cốt lõi giữa LDA/cluster cứng và HDBSCAN: HDBSCAN có thể đánh dấu outlier, còn LDA/cluster ép mọi document vào một topic. Vì vậy đừng đọc nhãn topic của document ngoài miền như sự thật.

Junk probe giữ stopword: topic chứa `the`, `and`; tỷ lệ stopword trong top-word là 0.167. LDA không tự lọc stopword. Trong production phải tiền xử lý, dùng `min_df/max_df`, hoặc thêm stopword list. Code tham khảo cũng cho thấy hiện tượng này: topic chứa `the`, `s`, `p` — tokenization và stopword chưa sạch.

Document mixed `the central bank and the senate debated inflation policy` có phân phối LDA `[0.492, 0.492, 0.016]`, đúng bản chất mixed membership: nó vừa finance vừa politics. Cluster chỉ có thể gán một nhãn, làm mất thông tin này.

### 4.6. Giới hạn

- Corpus 34 document; quá nhỏ cho kết luận về LDA/BERTopic.
- NPMI tự cài không phải `c_v` của gensim; giá trị không so sánh trực tiếp với paper.
- Chỉ chạy K=2..5; không khảo sát K lớn hơn.
- Main run chỉ một seed; seed probe cho thấy độ bất ổn định đáng kể.
- Cluster pipeline không phải BERTopic: không BERT, không UMAP, không HDBSCAN, không outlier -1.
- Purity chỉ tính trên 33 document có nhãn; không đo chất lượng trên outlier.

## 5. Bài 16 — Text Generation Before Transformers

### 5.1. N-gram và vấn đề zero-count

$$
P(w_i\mid w_{i-n+1:i-1})=\frac{count(w_{i-n+1:i})}{count(w_{i-n+1:i-1})}.
$$

Mọi n-gram chưa thấy có xác suất 0. Trên held-out text, chỉ cần một n-gram chưa thấy là perplexity bằng vô cực. Smoothing phân bổ lại khối lượng xác suất.

### 5.2. Laplace và Kneser-Ney

Laplace cộng 1 vào mọi count:

$$
P_{Lap}(w\mid u)=\frac{c(u,w)+1}{c(u)+V}.
$$

Interpolated absolute discounting:

$$
P_{KN}(w\mid u)=\frac{\max(c(u,w)-D,0)}{c(u)}+\lambda(u)P_{cont}(w),
\qquad
\lambda(u)=\frac{D\,N_{1+}(u)}{c(u)}.
$$

Kneser-Ney thay unigram raw frequency bằng **continuation probability**: từ xuất hiện sau bao nhiêu context khác nhau, không phải tổng số lần xuất hiện:

$$
P_{cont}(w)=\frac{|\{u:c(u,w)>0\}|}{\sum_{v}|\{u:c(u,v)>0\}|}.
$$

Trigram KN dùng bigram KN làm lower-order. Discount `D=0.75`.

### 5.3. Perplexity

$$
\mathrm{PPL}=\exp\left(-\frac{1}{N}\sum_{i}\log P(w_i\mid context_i)\right).
$$

Thấp hơn tốt hơn, nhưng chỉ so sánh được khi tokenization, vocabulary và tập test giống nhau.

### 5.4. Thiết kế và kết quả

Corpus: 30 câu train, 8 câu test, 3 câu novel, 1 câu OOV; vocabulary 30; 232 train token; 67 bigram type; 113 trigram type; OOV rate trên test 0.037. `<UNK>` xuất hiện 4 lần trong train, `</s>` 30 lần.

| Mô hình | Perplexity test |
|---|---:|
| Unigram Laplace | 17.020 |
| Bigram Laplace | 7.420 |
| Bigram KN | 3.205 |
| Trigram Laplace | 9.824 |
| Trigram KN | 2.346 |

Tổng xác suất KN trên 30 token dự đoán được bằng `1.000000000000` cho các context `<s>`, `the`, `cat`, `dog`, và các trigram context `<s> <s>`, `the cat`, `cat sat`.

| n | Test chưa thấy | Novel chưa thấy |
|---:|---:|---:|
| 2 | 0/62 (0.000) | 3/23 (0.130) |
| 3 | 2/62 (0.032) | 7/23 (0.304) |

### 5.5. Continuation và OOV

| Đại lượng | Giá trị |
|---|---:|
| Raw unigram P(francisco) | 0.100 |
| Continuation P(francisco) | 0.040 |
| KN P(francisco \| san) | 0.820 |
| KN P(francisco \| the) | 0.030 |
| Laplace P(francisco \| san) | 0.250 |
| Laplace P(francisco \| the) | 0.056 |

OOV probe: câu `the fox jumped over the fence .` có `fox`, `jumped`, `fence` ngoài vocabulary. Có `<UNK>`, perplexity trigram KN là **16.508**; không có `<UNK>`, perplexity là `inf` vì mọi xác suất gán cho các từ OOV bằng 0.

### 5.6. Sinh văn bản

| Cách | Output |
|---|---|
| Sample seed 1 | `a mouse ran across the cat sat on a . </s>` |
| Sample seed 7 | `the ball . </s>` |
| Sample seed 42 | `the . </s>` |
| Greedy | `the cat . </s>` |
| Beam top-1 | `the dog slept by the window . </s>` (normalized -0.575) |
| Beam top-2/3 | `the dog sat on the branch . </s>` / `the dog sat on the mat . </s>` (normalized -0.623) |

### 5.7. Phân tích

KN giảm perplexity bigram từ 7.420 xuống 3.205 (56.8%) và trigram từ 9.824 xuống 2.346 (76.1%). Đây là lợi ích của absolute discounting + continuation: KN không lãng phí xác suất cho bigram chưa thấy và không thổi phồng “francisco” chỉ vì nó xuất hiện nhiều lần sau “san”.

Sparsity cho thấy test in-domain gần như đã thấy hết bigram (0/62) nhưng vẫn còn 2/62 trigram chưa thấy (0.032). Novel test có 3/23 bigram (0.130) và 7/23 trigram (0.304) chưa thấy. Vì vậy smoothing là bắt buộc, không phải tùy chọn. Trigram sparsity cao hơn bigram, đúng với curse of dimensionality.

OOV probe: có `<UNK>`, perplexity trigram KN là 16.508; không có `<UNK>`, perplexity là `inf`. Con số 16.508 cao hơn perplexity test 2.346 vì câu OOV ra khỏi phân phối train; nó vẫn hữu hạn nhờ `<UNK>`.

Generation cho thấy đúng hiện tượng “locally plausible, globally incoherent”: các output đúng ngữ pháp cục bộ nhưng không có mạch nghĩa toàn câu. Greedy rơi vào đường xác suất cao nhất và dừng rất sớm; sampling đa dạng hơn nhưng có thể lặp/ngắt giữa cụm; beam tìm chuỗi có tổng log-prob cao hơn nhưng vẫn chỉ là mô hình bigram/trigram. Beam dùng length-normalized score để so các độ dài khác nhau; nếu không chuẩn hóa, beam có xu hướng thích chuỗi ngắn.

Code tham khảo dùng corpus nhỏ hơn (10 câu train, 2 câu test, vocab 28) và cho Laplace 10.29, KN 4.42. Con số tuyệt đối khác notebook, nhưng cùng chiều: KN thấp hơn Laplace. Không được so trực tiếp hai bộ số vì tokenization, vocabulary và test set khác nhau.

### 5.8. Giới hạn

- Corpus 30 câu; perplexity tuyệt đối không đại diện cho tiếng Anh thật.
- Chỉ bigram/trigram; không modified KN, không 4-gram/5-gram.
- Một split train/test; không cross-validation hay nhiều seed cho perplexity.
- Sampling không có temperature/top-k; beam không có coverage penalty.
- Không chạy KenLM, Shakespeare hay neural LM.
- Perplexity chỉ so sánh được khi tokenization và vocabulary giống nhau.

## 6. Mạch kiến thức và nhận xét chung

Bốn bài tạo thành một chuỗi từ **tìm** đến **đọc**, **tóm tắt collection** và **sinh**:

- Bài 14 cung cấp nền tảng retrieval: BM25, dense, fusion, rerank, metric.
- Bài 13 dùng retrieval đó để trả lời, nhưng nhấn mạnh reader không thể sửa lỗi retrieval và phải có abstention.
- Bài 15 chuyển từ document-level sang collection-level: không có nhãn, cần khám phá cấu trúc ẩn.
- Bài 16 quay lại mô hình sinh cổ điển, cung cấp baseline và hiểu biết về smoothing/perplexity trước khi so với neural LM.

Bốn nhận xét xuyên suốt:

1. **Khoảng cách lexical–semantic không biến mất.** Support gate của QA từ chối paraphrase; BM25 bỏ sót statute; reranker từ vựng không cứu được D01. Hybrid/RRF giúp nhưng không thay thế semantic model.
2. **Mỗi metric đo một thứ rất cụ thể.** EM khác F1; Hit@1 khác nDCG; purity khác coherence; perplexity phụ thuộc tokenization. Báo cáo phải nói rõ metric và cách gộp.
3. **Kết quả không cải thiện vẫn có giá trị.** Rerank không tăng metric; coherence âm; LDA dao động theo seed; KN tốt hơn Laplace nhưng vẫn sinh văn bản vô nghĩa toàn cục. Các kết quả này xác định giới hạn cần xử lý.
4. **Quy mô dữ liệu quyết định độ tin cậy.** Corpus 24–34 document và 30 câu train đủ để kiểm tra cơ chế, không đủ để kết luận về chất lượng production. Cần benchmark thật, nhiều seed và confidence interval.

## 7. Kiểm tra và tái chạy

### 7.1. Trạng thái

| Notebook | Tổng cell | Code cell đã chạy | Execution count | Nhóm kiểm tra | Code gốc |
|---|---:|---:|---|---:|---|
| Bài 13 | 12 | 5 | 1–5 | 15/15 | Exit code 0 |
| Bài 14 | 12 | 5 | 1–5 | 16/16 | Exit code 0 |
| Bài 15 | 12 | 5 | 1–5 | 17/17 | Exit code 0 |
| Bài 16 | 12 | 5 | 1–5 | 18/18 | Exit code 0 |

Tổng **66 nhóm kiểm tra** thành công. Không có output `error` trong cả bốn notebook; `nbformat.validate` chạy qua. Kiểm tra cấu trúc Phase 05 bằng `scripts/audit_lessons.py --phase 5` báo **29 bài, 0 vấn đề**.

Các kiểm tra bao gồm: chuẩn hóa EM/F1, recall@1, support gate, F1 biên, IDF, query OOV, vector đơn vị, nDCG, RRF tie, KN mass, OOV inf/finite, NMF shape, purity permutation, K sweep, termination và beam order.

### 7.2. Cách chạy

Mở notebook bằng kernel Python của môi trường ảo repo, chọn **Restart Kernel → Run All**. Notebook tự tìm code tham khảo từ repo hoặc thư mục con. Không cần chạy bài trước.

Từ thư mục gốc repo, dùng PowerShell:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 phases/05-nlp-foundations-to-advanced/13-question-answering/notebook/13-question-answering.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/notebook/14-information-retrieval-search.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 phases/05-nlp-foundations-to-advanced/15-topic-modeling/notebook/15-topic-modeling.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/notebook/16-text-generation-pre-transformer.ipynb
```

Không cần GPU, API key hoặc tải model/dataset ngoài. Code tham khảo dùng stdlib; phần thực hành dùng thêm NumPy. Jupyter/nbformat/nbclient là công cụ tạo/chạy notebook, không phải dependency ứng dụng. Không thêm package ngoài allowlist — **stays stdlib-first for educational clarity.**

## 8. Giới hạn và hướng mở rộng

Bốn notebook đều dùng dữ liệu tổng hợp nhỏ, một seed chính và metric tự cài. Chúng kiểm tra cơ chế và cách đọc kết quả, không đại diện cho benchmark NLP thật.

Hướng mở rộng có kiểm soát:

- **QA:** chạy RoBERTa-SQuAD hoặc LLM reader trên SQuAD; thêm RAGAS faithfulness/answer relevance; đo citation accuracy và refusal calibration trên tập lớn hơn.
- **IR:** thay PPMI-SVD bằng sentence-transformers/DPR; thêm cross-encoder thật; chạy BEIR hoặc bộ query–document có nhãn; bootstrap confidence interval.
- **Topic modeling:** chạy BERTopic với UMAP/HDBSCAN trên 20 Newsgroups; dùng gensim `c_v`; khảo sát K rộng hơn; chạy nhiều seed và báo trung bình/độ lệch.
- **N-gram:** modified Kneser-Ney, 4-gram/5-gram, KenLM, corpus Shakespeare; thêm temperature/top-k sampling; so với neural LM trên cùng tokenization.

Các hướng này cần môi trường nghiên cứu được phép và dependency ngoài allowlist; không thực hiện trong repo này để giữ tính stdlib-first.

## 9. Kết luận

Tuần 5 xây dựng một chuỗi kỹ năng gần với hệ thống NLP thực tế: retrieval lấy bằng chứng, QA đọc và từ chối khi thiếu bằng chứng, topic modeling khám phá cấu trúc collection, n-gram LM cung cấp baseline sinh chuỗi.

Kết quả thực nghiệm cho thấy:

- QA toy đạt EM/F1 hoàn hảo trên dữ liệu tự soạn nhưng thất bại với paraphrase và multi-hop; support gate là đánh đổi precision/recall, không phải giải pháp ngữ nghĩa.
- Hybrid RRF cải thiện nDCG/MRR so với BM25, nhưng reranker từ vựng không cứu được vocabulary mismatch; BM25 vẫn là baseline mạnh cho query exact.
- LDA cho topic dễ đọc và purity cao, NMF coherence cao hơn, cluster pipeline thấp hơn; coherence âm và seed instability cho thấy không thể kết luận từ một lần chạy.
- Kneser-Ney giảm perplexity đáng kể so với Laplace, nhưng văn bản sinh vẫn chỉ đúng cục bộ; OOV và sparsity là vấn đề trung tâm.

Kỹ năng quan trọng nhất rút ra là **thiết kế phép kiểm tra phù hợp với điều muốn kết luận**: đo retrieval recall trước EM, đọc nDCG cạnh Hit@1, đọc coherence cạnh purity, và chỉ so perplexity khi tokenization/vocabulary giống nhau. Điểm cao trên dữ liệu tổng hợp chỉ xác nhận cơ chế, không xác nhận chất lượng ngôn ngữ.

## Tài liệu và artifact tham khảo

- [Notebook QA](../phases/05-nlp-foundations-to-advanced/13-question-answering/notebook/13-question-answering.ipynb) · [Code QA](../phases/05-nlp-foundations-to-advanced/13-question-answering/code/main.py) · [Artifact QA](../phases/05-nlp-foundations-to-advanced/13-question-answering/outputs/skill-qa-architect.md)
- [Notebook IR](../phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/notebook/14-information-retrieval-search.ipynb) · [Code IR](../phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/code/main.py) · [Artifact IR](../phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/outputs/skill-retrieval-picker.md)
- [Notebook Topic](../phases/05-nlp-foundations-to-advanced/15-topic-modeling/notebook/15-topic-modeling.ipynb) · [Code Topic](../phases/05-nlp-foundations-to-advanced/15-topic-modeling/code/main.py) · [Artifact Topic](../phases/05-nlp-foundations-to-advanced/15-topic-modeling/outputs/skill-topic-picker.md)
- [Notebook N-gram](../phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/notebook/16-text-generation-pre-transformer.ipynb) · [Code N-gram](../phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/code/main.py) · [Artifact N-gram](../phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/outputs/prompt-lm-baseline.md)
