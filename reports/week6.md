# Báo cáo học tập tuần 6 — Từ NLP đến hội thoại và hệ thống có bằng chứng

**Chương trình:** AI Engineering from Scratch — Phase 05: NLP — Foundations to Advanced  
**Phạm vi:** Bài 17–29, gồm 13 bài cuối Phase 05  
**Ngày thực hiện và kiểm tra:** 25/11/2026  
**Môi trường:** Python 3.12.10, NumPy 2.5.4, kernel Python trong môi trường ảo repo.

## 1. Mục tiêu, phương pháp và phạm vi

Tuần 6 nối biểu diễn, truy xuất và sinh văn bản thành thành phần hệ thống: chatbot, đa ngôn ngữ, tokenizer, output cấu trúc, suy luận hỗ trợ, embedding/chunking, coreference/linking, đồ thị tri thức, đánh giá, ngữ cảnh dài và trạng thái hội thoại.

Mỗi notebook có lý thuyết, code mẫu, ba phần thực hành/phản ví dụ, kiểm tra có tên và diễn giải. Tất cả chạy từ kernel mới, tự tìm repo root và lưu output. Các fixture, dictionary, labels, KB và simulator được ghi rõ; không gọi chúng là benchmark pretrained model.

Báo cáo tổng hợp lý thuyết và kết quả thực thi, không ghi người học đã tự trả lời quiz hay hoàn thành các thí nghiệm mở rộng cần model/API. Không thực hiện giao dịch hoặc thay đổi dịch vụ ngoài máy.

### Tổng quan

| Bài | Trọng tâm | Kết quả tiêu biểu |
|---|---|---|
| 17 | Hybrid chatbot, tool protocol | Router 12/12; replay một mutation |
| 18 | Multilingual transfer/Unicode | VI 0.75→1.0 sau 4 nhãn đích |
| 19 | Byte BPE, segmentation | 71→48 token; round-trip đầy đủ |
| 20 | Constrained decoding/schema | 500/500 hợp lệ vs 1/500 |
| 21 | NLI và atomic claims | Lexical 0.40; limited parser 0.90 |
| 22 | Dense/sparse/multi-vector | Sparse Hit@1=1; SVD/late=0.875 |
| 23 | Chunking và cùng budget | All-fact 0.125–0.75 ở 12 từ |
| 24 | Coreference/clusters | Singleton pair F1=0, B³≈0.783 |
| 25 | Entity linking/NIL | Candidate recall 0.9; overall 11/12 |
| 26 | Relations/KG/provenance | 4/4 gold; span đúng chưa đủ |
| 27 | Evaluation/strict judge/gates | Mean 0.855 vẫn có catastrophic case |
| 28 | Long-context harness | Full retrieval chưa đủ tracing |
| 29 | DST/turn-level JGA | Own 18/18; baseline4 15/18 |

## 2. Bài 17 — Chatbots — luật, truy xuất và vòng công cụ

[Notebook](../phases/05-nlp-foundations-to-advanced/17-chatbots-rule-to-neural/notebook/17-chatbots-rule-to-neural.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/17-chatbots-rule-to-neural/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/17-chatbots-rule-to-neural/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** phân biệt bốn kiến trúc chatbot; tự xây router có từ chối; mô phỏng giao dịch có xác nhận; kiểm tra tính nhất quán giữa lời đáp và kết quả công cụ.



Chatbot theo luật dùng pattern, intent và slot; dễ kiểm tra trong miền hẹp nhưng thiếu bao phủ. Chatbot retrieval chọn câu trả lời đã duyệt; vẫn có thể chọn sai hoặc thông tin cũ dù không tự sinh câu. Seq2Seq/LLM sinh câu linh hoạt nhưng có thể trả lời không được nguồn hỗ trợ. Agent bổ sung vòng chọn hành động → gọi công cụ → quan sát → quyết định tiếp, với ngân sách bước và điều kiện dừng.

Routing lai cho phép FAQ đi vào retrieval, tác vụ thay đổi trạng thái đi qua quy trình xác nhận, câu ngoài miền được chuyển hỗ trợ. Similarity là tín hiệu so khớp, không phải xác suất đúng. Lời “đã hủy” chỉ được tạo sau công cụ trả kết quả thành công đã kiểm tra.

Ví dụ giao dịch dưới đây hoàn toàn trong bộ nhớ, không hủy đơn hay gửi yêu cầu ra ngoài. Planner được viết bằng luật, không phải LLM. Confirmation gắn với payload/version; idempotency bảo vệ việc gửi lại; budget bảo vệ vòng lặp.

### Thiết kế và thực nghiệm

Router có ba đường: FAQ, xác nhận hành động và chuyển hỗ trợ. FAQ dùng Jaccard sau bỏ một số stopword. Câu hỏi “how do I cancel my order” không đồng nghĩa yêu cầu “cancel my order A17”. Code gốc tìm từ nguy hiểm bằng substring nên “cancellation” cũng bị coi là destructive; bản thực hành dùng ranh giới từ và nhận biết câu hỏi hướng dẫn.

Sandbox có một đơn A17 trong bộ nhớ. Proposal giữ action/order/version; confirmation gắn payload; tool kiểm tra version trước mutation. Receipt theo request ID làm replay không lặp hành động. Đây là quy trình minh họa, không phải xác thực bảo mật hoặc giao dịch thật.
| Phép thử | Kết quả |
|---|---|
| Accuracy router trên 12 câu | 1.0000 |
| Số mutation sau xác nhận + replay | 1 |
| Confirmation cũ | stale |
| Planner lặp sau 4 bước | budget_exhausted |

### Phân tích

Router đúng 12/12 câu tự soạn không chứng minh chất lượng ngoài miền. Token xác nhận sai không đổi đơn; confirmation cũ bị từ chối; tool trả error kèm câu “claim success” vẫn được render là chưa hoàn thành. Proposal hoặc tool call chưa đủ để nói hành động đã xong; phải có receipt và trạng thái được xác minh.

Retrieval vẫn có thể chọn FAQ sai/cũ dù không tự sinh nội dung. Planner trong notebook là hàm xác định, không phải LLM agent.

**Giới hạn riêng:** Router, planner và công cụ đều là luật/bộ nhớ cục bộ; confirmation token là mã minh họa, không phải cơ chế xác thực bảo mật. Chưa có LLM, RAG neural, xác thực người dùng hoặc giao dịch thật.

## 3. Bài 18 — Multilingual NLP — chuyển giao, Unicode và đánh giá theo ngôn ngữ

[Notebook](../phases/05-nlp-foundations-to-advanced/18-multilingual-nlp/notebook/18-multilingual-nlp.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/18-multilingual-nlp/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/18-multilingual-nlp/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** hiểu shared vocabulary/representation, zero-shot/few-shot; đo theo ngôn ngữ; kiểm tra Unicode và giới hạn tokenization.



Multilingual representation hướng các cách diễn đạt tương đương về không gian chung. Zero-shot học task bằng nhãn nguồn rồi áp dụng sang đích không dùng nhãn đích; few-shot thêm ít nhãn đích. Chất lượng phụ thuộc dữ liệu, tokenizer và liên hệ ngôn ngữ, không chỉ số lượng ngôn ngữ được hỗ trợ.

Micro-average có thể bị ngôn ngữ đông mẫu chi phối; cần accuracy từng ngôn ngữ và macro-average. Cùng nghĩa cũng cần kiểm tra tính nhất quán xuyên ngôn ngữ. Unicode NFC/NFD có thể biểu diễn chữ có dấu khác nhau; normalization đúng giúp tránh vocabulary giả phân mảnh nhưng không đồng nghĩa hiểu nghĩa.

Trong notebook, alignment do từ điển khái niệm viết tay, classifier logistic được học bằng NumPy. Đây không phải XLM-R hay bằng chứng zero-shot của transformer. Mô phỏng nguồn ngôn ngữ ba đặc trưng của code gốc cũng không phải accuracy quan sát.

### Thiết kế và thực nghiệm

Logistic classifier học bằng gradient descent NumPy từ 12 câu tiếng Anh. Feature thứ nhất là sentiment chung do dictionary EN/ES/VI viết tay; feature thứ hai mã hóa slang “đỉnh/chán”. Zero-shot không có nhãn để học trục slang; few-shot thêm bốn câu Việt khác test.

Dictionary đã cung cấp tri thức alignment, nên kết quả không chứng minh transformer tự học chuyển giao ngôn ngữ.
| Mô hình | Ngôn ngữ | Số test | Accuracy |
|---|---|---|---|
| zero-shot-dictionary | en | 10 | 1.0000 |
| zero-shot-dictionary | es | 4 | 1.0000 |
| zero-shot-dictionary | vi | 8 | 0.7500 |
| few-shot-dictionary | en | 10 | 1.0000 |
| few-shot-dictionary | es | 4 | 1.0000 |
| few-shot-dictionary | vi | 8 | 1.0000 |

### Phân tích và Unicode

Zero-shot có micro 20/22≈0.9091, macro≈0.9167; few-shot đạt 1.0 trên ba nhóm nhờ học slang. EN có 10 test, ES 4, VI 8: macro cho mỗi ngôn ngữ cùng trọng lượng, còn micro theo số mẫu.

ASCII regex làm vỡ từ Việt có dấu; NFC/NFD có thể khác chuỗi gốc nhưng sau normalization phải cho feature bằng nhau. Byte/word ở vài câu mẫu là EN 4.5, VI 4.8571, ES 4.25, Hindi 10.5. Đây là byte của câu cụ thể, không phải model-token fertility hoặc kết luận toàn ngôn ngữ. Regex Unicode đơn giản chưa đủ xử lý Devanagari.

Hai cặp dịch có prediction nhất quán vì cùng dictionary; cần dữ liệu rộng, encoder và tokenizer thật để đánh giá cross-lingual transfer tổng quát.

**Giới hạn riêng:** Ba ngôn ngữ phân loại, corpus rất nhỏ; alignment viết tay và slang feature thiết kế sẵn. Chưa train encoder multilingual, chọn nguồn ngôn ngữ thực hoặc dùng tokenizer pretrained; script Devanagari cần tokenizer chuyên biệt hơn regex Unicode.

## 4. Bài 19 — Subword tokenization — byte BPE, WordPiece và Unigram

[Notebook](../phases/05-nlp-foundations-to-advanced/19-subword-tokenization/notebook/19-subword-tokenization.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/19-subword-tokenization/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/19-subword-tokenization/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** học BPE có thứ tự merge; bảo toàn UTF-8 và whitespace; phân biệt WordPiece greedy với Unigram Viterbi; phát hiện tokenizer drift.



BPE đếm cặp liền kề có trọng số rồi gộp cặp phổ biến nhất. Vocabulary encoder phải giữ base symbols và toàn bộ merge tokens, không chỉ token còn xuất hiện trong corpus cuối. Byte BPE bắt đầu 256 byte, vì thế biểu diễn được chuỗi Unicode hợp lệ bất kỳ khi decode lại UTF-8, dù một token riêng có thể chưa là ký tự hoàn chỉnh.

WordPiece inference thường greedy longest-match với dấu continuation; Unigram chọn phân đoạn có tích xác suất lớn nhất bằng dynamic programming, không nhất thiết chọn token dài nhất. SentencePiece là công cụ huấn luyện BPE/Unigram trên raw text; không phải một thuật toán thứ tư.

Token ID là chỉ số theo vocabulary cụ thể. Cùng token string nhưng đổi thứ tự ID làm embedding lookup thay đổi. Cần phiên bản/hash tokenizer khớp model. Notebook không dùng tokenizer của một API hay checkpoint cụ thể.

### Thiết kế và kết quả

Byte BPE giữ đủ 256 byte cơ sở và mọi merge token, không chỉ token còn lại trong corpus cuối. Corpus có EN/VI; tie chọn theo thứ tự byte để tất định. Encode áp merge đúng thứ tự, decode nối byte trước khi giải mã UTF-8.
| Merge | Vocab giữ lại | Token held-out |
|---|---|---|
| 0 | 256 | 71 |
| 16 | 272 | 60 |
| 64 | 320 | 48 |

### Phân tích

Bốn chuỗi test gồm EN, VI, emoji/newline và Nhật cho tổng 71→60→48 token khi tăng merge. Round-trip còn kiểm tra chuỗi rỗng, nhiều khoảng trắng, tab và chữ NFD. Không mất dấu/whitespace, nhưng corpus nhỏ chưa nói tokenizer nào tốt cho ngôn ngữ thực.

WordPiece với vocab đặt tay trả [un, ##happy] cho unhappy và UNK cho unseen. Probe Unigram: greedy ab+c có xác suất 0.005; Viterbi chọn a+bc có xác suất 0.14. Tối ưu log-probability toàn chuỗi khác với chọn token dài nhất từng bước.

Đảo thứ tự token-ID làm hash vocabulary thay đổi dù tập token giống nhau. Embedding model tra theo ID nên cần version tokenizer cùng checkpoint. Chưa cài vòng EM/pruning Unigram hoặc huấn luyện WordPiece; hai phần này chỉ là inference.

**Giới hạn riêng:** Byte BPE corpus nhỏ; chưa EM Unigram, huấn luyện WordPiece, SentencePiece/tiktoken hoặc vocabulary pretrained; không dùng token count để ước lượng giá API.

## 5. Bài 20 — Structured outputs và constrained decoding

[Notebook](../phases/05-nlp-foundations-to-advanced/20-structured-outputs-constrained-decoding/notebook/20-structured-outputs-constrained-decoding.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/20-structured-outputs-constrained-decoding/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/20-structured-outputs-constrained-decoding/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** mask logits bằng FSM; xử lý token nhiều ký tự và EOS; tách JSON syntax, schema và tính đúng nội dung.



Constrained decoding loại các token không có continuation hợp lệ trước sampling. FSM theo dõi grammar; với tokenizer thật, một token có thể chứa nhiều ký tự nên phải kiểm tra toàn bộ token đi qua các trạng thái. EOS chỉ hợp lệ ở trạng thái chấp nhận. Constraint có dead end phải báo lỗi, không softmax một hàng toàn âm vô cực.

Valid JSON chỉ là parse được. Schema thêm kiểu, enum, trường bắt buộc, range và additional properties. Cả hai vẫn không xác nhận câu trả lời đúng nguồn. Retry sau validation khác masking trong quá trình sinh. Trường không biết nên có null nếu task cho phép, tránh grammar buộc tạo giá trị giả.

Notebook dùng logits ngẫu nhiên Gaussian và validator nhỏ tự viết; không phải LLM hoặc implementation đầy đủ JSON Schema.

### Thiết kế và kết quả

FSM nhận điện thoại dạng 3-3-4 chữ số. Vocabulary có cả token nhiều ký tự 123- và EOS; adapter phải kiểm tra toàn token đi qua mọi trạng thái. EOS chỉ hợp lệ ở accept state, dead end báo lỗi.

Sampler dùng logits Gaussian, không phải model ngôn ngữ. Cùng 500 seeds cho mỗi chế độ:
| Constraint | Mẫu hợp lệ | Tổng |
|---|---|---|
| Không | 1 | 500 |
| Có | 500 | 500 |

### JSON syntax, schema và semantic correctness

Validator tự viết có ba lớp parse/schema/evidence, từ chối NaN, duplicate key, confidence boolean và enum sai.
| Fixture | Trạng thái |
|---|---|
| valid | valid_structure_and_span |
| wrong-meaning | valid_structure_and_span |
| bad-enum | schema |
| bad-bool | schema |
| fake-span | evidence |
| nan | syntax |
| duplicate | syntax |
| truncated | syntax |

Review positive dùng evidence terrible vẫn hợp cấu trúc và substring dù sai ý. Grammar chỉ bảo đảm dạng continuation được hỗ trợ; số đúng regex chưa chắc là số được cấp. Schema-valid chưa xác nhận đúng nguồn. Chưa chạy native API/Outlines/XGrammar hoặc đo field-order trên LLM.

**Giới hạn riêng:** Logits ngẫu nhiên, grammar điện thoại hữu hạn và schema giới hạn; chưa Outlines/XGrammar/native API. Chưa đo ảnh hưởng field order lên chất lượng một LLM.

## 6. Bài 21 — Natural Language Inference — entailment, contradiction, neutral

[Notebook](../phases/05-nlp-foundations-to-advanced/21-nli-textual-entailment/notebook/21-nli-textual-entailment.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/21-nli-textual-entailment/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/21-nli-textual-entailment/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** phân biệt thiếu bằng chứng với mâu thuẫn; so lexical baseline với bộ phân tích quan hệ giới hạn; đo macro-F1; kiểm tra atomic claims.



Premise là bằng chứng, hypothesis là phát biểu cần xét. Entailment: premise hỗ trợ hypothesis; contradiction: premise bác bỏ; neutral: chưa quyết định. Thiếu hỗ trợ không đồng nghĩa phát biểu sai ngoài đời. NLI có hướng: đảo premise/hypothesis có thể đổi nhãn.

Mô hình neural thường encode hai đoạn rồi phân loại ba nhãn. Zero-shot classification biến nhãn task thành hypothesis; cần hiệu chỉnh template/ngưỡng. Hypothesis-only shortcuts và lexical overlap có thể cho điểm đẹp nhưng bỏ qua vai trò chủ thể/đối tượng, phủ định hoặc lượng từ.

Notebook không tải NLI model: một bộ phân tích văn phạm rất hẹp minh họa khác biệt giữa tập từ và mệnh đề, kèm ví dụ ngoài grammar để thấy giới hạn. Không gọi overlap là xác suất entailment.

### Thiết kế và metric

20 cặp có exact, negation, role-swap, đổi subject/object, số lượng, modality và hai entailment ngoài grammar. Lexical baseline là hàm code gốc chạy trên bộ mới; limited parser chỉ hỗ trợ một số SVO/quantity forms, không dùng gold trong predictor.
| Phương pháp | Accuracy | Macro-F1 |
|---|---|---|
| Majority | 0.4000 | — |
| Lexical | 0.4000 | 0.3571 |
| Limited parser | 0.9000 | 0.9074 |

### Phân tích lỗi

Baseline lexical ở bộ mới chỉ 0.4, trong khi code gốc đạt 10/12 trên corpus dễ hơn; không so hai corpus như cùng một phép đo. Role-swap giữ nguyên token nhưng đổi quan hệ. “Mira called Noor” không hỗ trợ “Noor called Mira”; dưới thế giới mở là neutral, không tự contradiction.

Đúng 5 robots hỗ trợ ít nhất 3, bác bỏ ít nhất 7; chiều ngược “ít nhất 3→đúng 5” là neutral. Parser đạt 18/20 nhưng bỏ hai paraphrase purchased car→bought vehicle và doctor→employed. Điểm cao do grammar hợp thiết kế bộ test, không phải NLI tổng quát.

Ba atomic claims lần lượt entailment/contradiction/neutral, supported fraction 1/3. Nếu context vừa hỗ trợ vừa bác bỏ, trả conflicting_evidence. Neutral là thiếu quyết định từ nguồn, không chứng minh phát biểu sai ngoài đời.

**Giới hạn riêng:** Không MNLI/ANLI/HANS pretrained, không zero-shot neural hoặc NLI tài liệu dài. Chưa xử lý trợ động từ, morphology hoặc scope đầy đủ.

## 7. Bài 22 — Embedding — dense, sparse, late interaction và ngân sách lưu trữ

[Notebook](../phases/05-nlp-foundations-to-advanced/22-embedding-models-deep-dive/notebook/22-embedding-models-deep-dive.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/22-embedding-models-deep-dive/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/22-embedding-models-deep-dive/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** so ba dạng biểu diễn cùng corpus/qrels; đo MRR/Recall; quan sát cắt chiều, quantization và query OOV.



Dense lưu một vector mỗi đoạn; sparse lưu trọng số từ vựng; multi-vector lưu nhiều vector token và late interaction tổng hợp MaxSim. Các dạng này đánh đổi khả năng khớp, dung lượng và chi phí chấm điểm.

Với vector đơn vị, dot product bằng cosine. MaxSim tính tổng theo query token của similarity lớn nhất với doc token; không đổi thành max duy nhất toàn ma trận. Matryoshka cần mục tiêu huấn luyện cho các prefix dimension; cắt một vector hashing/SVD không biến nó thành Matryoshka.

Notebook dùng TF-IDF, SVD và token vectors từ SVD, không phải SPLADE/BGE/ColBERT pretrained. Mọi phép so dùng cùng qrels nhỏ, xử lý zero-vector bằng abstention thay vì xếp hạng theo tie ngẫu nhiên.

### Thiết kế và kết quả retrieval

10 document, 74 từ vocabulary, tám query có một gold. Fit TF-IDF/SVD từ corpus, không dùng qrels. Dense là SVD tám chiều; sparse là TF-IDF; late interaction dùng SVD token vectors và tổng MaxSim theo từng query token.
| Mode | Hit@1 | MRR | Recall@3 |
|---|---|---|---|
| sparse | 1.0000 | 1.0000 | 1.0000 |
| dense | 0.8750 | 0.9375 | 1.0000 |
| late | 0.8750 | 0.9375 | 1.0000 |

Sparse hoàn hảo trên bộ nhỏ; SVD/late đúng top-1 ở 7/8. Query được gọi paraphrase vẫn có token before khớp document phù hợp, nên sparse thắng không chứng minh đã hiểu đồng nghĩa. Query hoàn toàn OOV được abstain thay vì chọn document theo tie.

### Dimension và quantization
| SVD chiều | Hit@1 | MRR | Recall@3 |
|---|---|---|---|
| 2 | 0.8750 | 0.9375 | 1.0000 |
| 4 | 0.7500 | 0.8750 | 1.0000 |
| 8 | 0.8750 | 0.9375 | 1.0000 |

Cắt SVD không phải Matryoshka: chưa objective huấn luyện prefix cho retrieval. Chất lượng 2/4/8 chiều không tăng đều. Int8 đối xứng theo từng vector, phục hồi/normalize cho max pairwise cosine error khoảng 0.006477; đây là sai số biểu diễn trên 10 vector, không phải benchmark accuracy.
| Chiều | Float32 MiB/100k | Int8 MiB/100k |
|---|---|---|
| 256 | 97.6562 | 24.4141 |
| 768 | 292.9688 | 73.2422 |
| 1536 | 585.9375 | 146.4844 |

Payload int8 trong bảng chưa tính scale; hệ thực còn index/metadata/overhead. Chưa đo ANN/latency hoặc encoder pretrained; không gọi SVD là BGE hoặc TF-IDF là SPLADE.

**Giới hạn riêng:** SVD là mô hình phân bố tuyến tính nhỏ; token late interaction không phải ColBERT, TF-IDF không phải SPLADE. Chưa MTEB, encoder pretrained, latency hoặc index ANN.

## 8. Bài 23 — Chunking cho RAG — ranh giới, truy xuất và coverage

[Notebook](../phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag/notebook/23-chunking-strategies-rag.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** chia theo từ/câu/đoạn, bảo toàn offset và doc ID; so overlap, parent-child và context prefix; đo coverage đầy đủ cho câu multi-fact.



Chunk nhỏ tập trung tín hiệu nhưng có thể cắt đứt bằng chứng; chunk lớn thêm ngữ cảnh nhưng nhiễu và tốn ngân sách. Overlap lặp vùng biên, tăng chi phí index nhưng không bảo đảm tăng recall. Recursive ưu tiên ranh giới lớn rồi fallback nhỏ hơn để thực sự giữ max size.

Parent-child truy xuất child nhưng trả parent, phải deduplicate bằng cặp doc ID/parent ID. Contextual prefix thêm metadata nguồn cho index; không được bịa facts hoặc dùng gold answer. Late chunking cần encoder token có ngữ cảnh toàn tài liệu trước pooling, khác với chỉ thêm tiêu đề.

Notebook đếm whitespace-word, không gọi đó là model token. Coverage yêu cầu mọi span chứng cứ của query được bao phủ; any-one-answer hit sẽ đánh giá quá lạc quan với multi-hop.

### Thiết kế và metric

Ba tài liệu hư cấu có tổng 74 whitespace-word và tám query cần một hoặc nhiều spans. Chunk giữ doc/start/end; recursive fallback bảo đảm cap 12 từ. Parent truy xuất child rồi trả parent dedup theo doc. Context prefix là tiêu đề có sẵn, không dùng gold answer/LLM.
| Chiến lược | Chunks | Index words | All-fact@2 | Context words trung bình |
|---|---|---|---|---|
| fixed | 7 | 74 | 1.0000 | 18.5000 |
| overlap | 9 | 98 | 1.0000 | 21.5000 |
| recursive | 9 | 74 | 1.0000 | 17.2500 |
| sentence | 9 | 74 | 1.0000 | 15.6250 |
| semantic | 11 | 74 | 1.0000 | 12.2500 |
| parent | 10 | 74 | 1.0000 | 28.0000 |
| contextual | 9 | 92 | 1.0000 | 15.6250 |

Mọi strategy đều đạt 1.0 khi không chặn context, nhưng trả 12.25–28 từ trung bình. Overlap tăng index từ 74 lên 98 mà chưa tăng coverage. Parent nguyên doc hưởng context lớn hơn nên không được coi tốt hơn miễn phí.

### Đối chứng cùng tổng ngân sách 12 từ
| Chiến lược | All-fact coverage | Any-fact hit |
|---|---|---|
| fixed | 0.6250 | 0.8750 |
| overlap | 0.5000 | 1.0000 |
| recursive | 0.7500 | 1.0000 |
| sentence | 0.5000 | 1.0000 |
| semantic | 0.7500 | 1.0000 |
| parent | 0.1250 | 0.3750 |
| contextual | 0.5000 | 1.0000 |

Recursive và lexical-semantic đạt all-fact 0.75, fixed 0.625, overlap/sentence/contextual 0.5, parent 0.125. Parent bị cắt từ đầu nên mất chứng cứ cuối: đây là ảnh hưởng policy trả/cắt context, không phải kết luận parent nói chung kém.

Overlap có any-hit 1.0 nhưng all-fact 0.5: tìm một mảnh chưa đủ trả câu multi-fact. Coverage theo union offset mới kiểm tra đã lấy đủ dữ liệu, chưa kiểm tra reader hiểu hoặc giữ đúng thứ tự. Semantic ở đây chỉ lexical similarity; prefix tiêu đề không phải late chunking.

**Giới hạn riêng:** Ba tài liệu, tám query tự soạn, whitespace-word budget, lexical retriever. Parent nguyên doc chỉ hợp bộ nhỏ; chưa late chunking neural, contextual summary bằng LLM hoặc benchmark RAG.

## 9. Bài 24 — Coreference — mention spans, antecedent và clustering

[Notebook](../phases/05-nlp-foundations-to-advanced/24-coreference-resolution/notebook/24-coreference-resolution.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/24-coreference-resolution/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/24-coreference-resolution/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** giữ span chính xác, so antecedent recency với abstention, đánh giá pairwise và B-cubed; đọc singleton/overmerge/cataphora.



Coreference gom mention cùng thực thể: tên, danh ngữ và đại từ. Mention detection khác antecedent resolution: không phát hiện span thì downstream không thể phục hồi liên kết đó. Mention-pair, mention-ranking và span-based neural là các cách tổ chức bài toán.

Recency là baseline, không quyết định nghĩa. Hai người cùng có thể là antecedent cần giữ mơ hồ thay vì đoán giới tính từ tên. Cataphora có đại từ đứng trước tên nên resolver chỉ nhìn quá khứ bỏ lỡ. Singular they không tự đồng nghĩa plural.

Cluster được đo bởi nhiều metric; notebook chỉ cài pairwise F1 và B³ trên cùng mention universe, không gọi đó là CoNLL F1 (cần MUC/CEAF). Singleton baseline có thể đạt B³ đáng kể dù không khôi phục liên kết nào.

### Thiết kế và metric

Năm văn bản có 14 mention với span/cluster annotation. Feature person/org/object khai báo, không suy giới tính từ tên. “Mira met Noor. She smiled.” được gold policy giữ She chưa link vì mơ hồ; không khẳng định mọi corpus dùng cùng convention.
| Policy | Pair F1 | B³ P | B³ R | B³ F1 |
|---|---|---|---|---|
| singleton | 0.0000 | 1.0000 | 0.6429 | 0.7826 |
| merge_all | 0.1042 | 0.1224 | 1.0000 | 0.2182 |
| recency | 0.8000 | 0.9286 | 0.9286 | 0.9286 |
| abstain | 0.8889 | 1.0000 | 0.9286 | 0.9630 |

### Phân tích

Singleton không khôi phục link nào: pairwise F1=0 nhưng B³ F1≈0.7826. Merge-all recall=1 nhưng precision thấp. Abstention tránh over-link She nên pair F1 tăng 0.8→0.8889.

Dictionary detector cố ý bỏ a drone: exact-span precision 1.0, recall 13/14≈0.9286, F1≈0.9630. Clustering phía trên dùng mention vàng, không phải score end-to-end. Resolver chỉ nhìn trước nên bỏ cataphora “When she arrived, Mira smiled.”; singular they không bị mặc định plural.

Pairwise/B³ chưa phải CoNLL F1: chưa MUC/CEAF. Cần tách detection và linking, ghi annotation policy và đọc nhiều metric.

**Giới hạn riêng:** Mention/feature được annotation thủ công; resolver local chưa dùng syntax tree hoặc neural encoder. Chỉ pairwise/B³, chưa MUC/CEAF/CoNLL, cross-doc hoặc OntoNotes.

## 10. Bài 25 — Entity Linking — candidates, disambiguation và NIL

[Notebook](../phases/05-nlp-foundations-to-advanced/25-entity-linking/notebook/25-entity-linking.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/25-entity-linking/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/25-entity-linking/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** tự xây alias index/KB cục bộ; đo candidate recall và conditional accuracy riêng; hiệu chỉnh NIL trên dev; kiểm tra popularity bias.



NER tìm mention span, coreference nối mention cùng thực thể, entity linking gán ID trong KB. Candidate generation đặt trần cho hệ: gold không nằm trong candidates thì reranker không chọn được. Không gọi candidate recall là mention detection recall.

Disambiguation dùng context, prior hoặc embedding. Prior giúp mention phổ biến nhưng có thể kéo về thực thể nổi tiếng khi context đang chỉ thực thể hiếm. NIL biểu thị không có entity phù hợp hoặc không đủ bằng chứng; phải đánh giá false link và false NIL riêng.

Generative linking có trie/whitelist chỉ bảo đảm ID thuộc KB, không bảo đảm đúng entity. KB dưới là fixture với ID nội bộ, không phải snapshot Wikidata/Wikipedia.

### Thiết kế và kết quả

KB fixture chín entity, aliases Jordan/Paris/Apple/Python; context Jaccard sau khi bỏ mention cộng prior. Sáu dev chọn threshold 0.08/margin 0.08; 12 test có context khác. Alias Professor Jordan cố ý thiếu J-ML để đo candidate miss, không thêm gold vào candidates.
| Metric | Giá trị |
|---|---|
| Candidate recall in-KB | 0.9000 |
| Conditional accuracy khi có gold | 1.0000 |
| Accuracy toàn hệ | 0.9167 |
| NIL precision | 1.0000 |
| NIL recall | 1.0000 |

### Popularity bias và phân tích
| Prior alpha | Prediction với context ML |
|---|---|
| 0.0000 | J-ML |
| 0.1000 | J-ML |
| 0.8000 | J-SPORT |

Conditional accuracy 1.0 vẫn không cứu gold bị thiếu; toàn hệ 11/12. Hai NIL fixture cho NIL P/R=1.0 chưa đủ calibration thực. Prior 0/0.1 chọn J-ML, prior 0.8 kéo về J-SPORT dù context ML.

ID thuộc whitelist chỉ bảo đảm membership, không đúng referent. NIL có thể do alias thiếu/bằng chứng yếu, chưa chứng minh entity không tồn tại. Candidate recall khác recall phát hiện mention.

**Giới hạn riêng:** KB chín entity và 12 test; gold mentions có sẵn; chưa NER end-to-end, Wikipedia dump, neural BLINK/GENRE hay AIDA-CoNLL.

## 11. Bài 26 — Relation Extraction và Knowledge Graph có provenance

[Notebook](../phases/05-nlp-foundations-to-advanced/26-relation-extraction-kg/notebook/26-relation-extraction-kg.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/26-relation-extraction-kg/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/26-relation-extraction-kg/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** trích quan hệ có hướng, negation/modality và ngày; giữ offsets nguồn; kiểm tra provenance và hỗ trợ ngữ nghĩa; truy vấn đồ thị ID chuẩn hóa.



Triple gồm subject, relation, object; quan hệ có hướng, nên founded(person,org) khác founded_by(org,person). ID ontology phải đúng định nghĩa và hướng, không lấy mã property rồi tùy ý gán nhãn. Notebook dùng ontology nội bộ, không khẳng định mapping Wikidata của code mẫu là chuẩn.

NER/coreference/linking chuẩn hóa node trước khi ghép cạnh. Provenance lưu document, span và evidence; offsets khớp chỉ chứng minh câu trích có thật, chưa chứng minh triple đúng vai trò hoặc phủ định. Cần verification theo nội dung và giữ qualifier thời gian khi có.

Pattern extractor dễ kiểm tra nhưng bỏ sót paraphrase; generative extraction linh hoạt hơn nhưng vẫn cần kiểm chứng. Đồ thị có cạnh sai sẽ truyền lỗi sang multi-hop query.

### Thiết kế và kết quả

Sáu câu hư cấu chứa founded, CEO, acquired, phủ định, bị động và modal. Full-sentence regex trích subject/relation/object/year kèm evidence và component anchors. Entity dictionary đưa về ID nội bộ; không tùy ý dùng mã ontology ngoài khi chưa kiểm tra định nghĩa/hướng.

Trích/xác minh 4/4 gold, P/R/F1=1.0. Phủ định Mira did not found Cedar Labs và modal Kai may acquire Brook Inc không thành positive edges. Passive Cedar Labs was founded by Lian giữ cạnh Lian→Cedar.

Graph có bốn cạnh; load trùng không nhân provenance. Founder Aster trả P-MIRA, acquired target trả O-BROOK. Year là qualifier trong key để tránh gộp mốc khác nhau.
| Probe | Surface span | Semantic rule |
|---|---|---|
| correct | Có | Có |
| wrong_relation | Có | Không |
| wrong_year | Có | Không |
| wrong_span | Không | Không |

### Phân tích verification

Relation/year sai vẫn có entity anchors và evidence thật nên surface gate qua, semantic rule chặn. Offset sai bị surface gate chặn. Provenance chỉ xác nhận chuỗi nguồn tồn tại, chưa xác nhận mọi quan hệ suy ra đúng.

Semantic verifier chạy lại cùng grammar nên chưa độc lập hoặc tổng quát; perfect bốn facts không đại diện RE ngoài miền. Chưa coreference/linking học được hoặc graph store thực.

**Giới hạn riêng:** Source hư cấu sáu câu, bốn gold; entity dictionary/grammar có sẵn. Chưa REBEL/LLM, entity linking học được, graph store thực hoặc xử lý đầy đủ phủ định/paraphrase.

## 12. Bài 27 — Đánh giá LLM/RAG — metric, parsing, calibration và regression

[Notebook](../phases/05-nlp-foundations-to-advanced/27-llm-evaluation-frameworks/notebook/27-llm-evaluation-frameworks.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/27-llm-evaluation-frameworks/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/27-llm-evaluation-frameworks/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** phân biệt faithfulness/relevance/context P/R; từ chối judge output hỏng; đo Spearman có ties; minh họa mean che lỗi và positional bias.



Faithfulness hỏi claims có được retrieved context hỗ trợ; correctness hỏi có đúng theo reference/task; relevance hỏi có trả lời câu hỏi. Context precision xem chunks liên quan, context recall xem đủ bằng chứng cần thiết. Chúng không thay nhau.

RAGAS/DeepEval là công cụ tổ chức metric/eval; G-Eval là phương pháp judge theo rubric. Một hàm overlap không trở thành LLM judge khi đặt tên G-Eval. Judge cần phiên bản, rubric, dữ liệu chuẩn và kiểm tra lệch; parse lỗi phải được ghi nhận, không silently drop để tăng mean.

Notebook dùng annotation tổng hợp và judge JSON fixtures; không gọi RAGAS, DeepEval, NLI model hoặc LLM. Tương quan dưới là kiểm tra công thức trên nhãn tự soạn, không phải calibration với người chấm thật.

### Metric và annotation

Năm cases có claim/evidence labels tự soạn. Faithfulness khác correctness/relevance: một câu đúng context có thể lạc đề; context recall tốt không sửa được generator sai.
| Case | Annotated support | Overlap faithfulness | Context P | Context R |
|---|---|---|---|---|
| supported | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| polarity | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| partial | 0.5000 | 0.5000 | 1.0000 | 0.5000 |
| off-topic | 1.0000 | 1.0000 | 0.5000 | 1.0000 |
| empty | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Polarity có support=0 nhưng overlap=1; off-topic có support=1 nhưng không trả question. AP theo vị trí relevant chunk được kiểm tra riêng với precision không xét thứ hạng.

### Judge parsing, regression và calibration

Judge JSON là fixture, không đến từ LLM. Năm trên bảy payload bị từ chối (failure rate≈0.7143): NaN, bool, duplicate key, score ngoài range hoặc parse hỏng không bị bỏ qua âm thầm. Gate fail-closed khi có mẫu không chấm được.

Chín case 0.95 và một case 0 cho mean=0.855 nhưng gate min-case vẫn chặn. Mean đẹp chưa loại catastrophic failure.

Spearman có average ranks cho ties trên 12 rubric labels/mock scores cho rho≈0.9094. Đây là kiểm tra công thức trên nhãn tự soạn, không phải calibration với người chấm thật. Mock judge luôn chọn vị trí đầu được chạy ba cặp theo hai thứ tự: agreement=0, phát hiện bias đã lập trình. Chưa chạy RAGAS/DeepEval/G-Eval thật.

**Giới hạn riêng:** Fixtures có annotation do người viết soạn; chưa có LLM judge, người chấm độc lập, RAGAS/DeepEval/G-Eval thật hoặc ước lượng chi phí/API.

## 13. Bài 28 — Long-context evaluation — retrieval, tracing và aggregation

[Notebook](../phases/05-nlp-foundations-to-advanced/28-long-context-evaluation/notebook/28-long-context-evaluation.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/28-long-context-evaluation/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/28-long-context-evaluation/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** xây harness NIAH có độ dài cuối chính xác; quét vị trí/độ dài/seed; đo multi-key, tracing và aggregation; phân biệt simulator với benchmark LLM.



Context window là giới hạn đầu vào, không bảo đảm truy hồi hoặc suy luận hiệu quả trên mọi vị trí. NIAH tìm một dữ kiện; multi-needle cần nhiều dữ kiện; variable tracing cần nối chuỗi tham chiếu; aggregation cần tổng hợp toàn nguồn. RULER, LongBench và MRCR mở rộng các kiểu yêu cầu khác nhau; không thể gọi một regex scanner là kết quả trên các benchmark này.

Độ dài phải tính sau khi thêm needle. Exact-match không được dùng phép chứa substring. Cần ghi đơn vị (word/byte/model token), depth thực tế, context budget, task, solver và seed; không trộn retrieval với reasoning.

Notebook là test harness trên solver xác định: prefix/edge budgets và full scan. Cơ chế mất vùng giữa được lập trình sẵn, không phải bằng chứng model thật có lost-in-the-middle hay giới hạn token cụ thể.

### Harness và NIAH

Filler không chứa keys. Needle thay đúng một whitespace unit nên độ dài cuối bằng L. NIAH có 4 lengths × 5 depths × 3 seeds=60 cases; prefix/edges nhìn tối đa 256 units; full-direct đọc hết nhưng lookup một bước; full-trace theo đủ chain.
| Depth | 128 units | 512 units | 2048 units | 8192 units |
|---|---|---|---|---|
| 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 0.2500 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| 0.5000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| 0.7500 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |

L=512, depth=0.5 đặt needle ở index 256, ngoài prefix [0,255]. Độ dài lớn nhất trong grid qua mọi depth ở ngưỡng 90% là 128 units. Đó là hệ quả policy/grid, không phải context capacity của model.

### Retrieval, tracing và aggregation
| L | Policy | Single | Multi | Trace | Aggregate |
|---|---|---|---|---|---|
| 128 | prefix | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| 128 | edges | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| 128 | full-direct | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| 128 | full-trace | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2048 | prefix | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2048 | edges | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2048 | full-direct | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| 2048 | full-trace | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Full-direct truy hồi đủ keys nhưng trace=0 vì chỉ trả X2 thay vì theo X1→X2→X3→cedar. Full-trace mới giải đúng chain. Prefix/edges mất dữ kiện khi vị trí ra ngoài vùng đọc.

Cutoff/lỗi giữa được lập trình sẵn, không phải lost-in-the-middle quan sát từ LLM. Seeds chỉ đổi filler, chưa tạo bằng chứng ngôn ngữ độc lập. Exact-match không dùng substring pine trong pineapple. Chưa benchmark chính thức RULER/LongBench/MRCR hoặc latency/TTFT.

**Giới hạn riêng:** Không gọi LLM/API, không model token, không kết quả benchmark chính thức, không đo prefill/TTFT. Lost-in-the-middle và capacity cutoff ở đây do policy lập trình.

## 14. Bài 29 — Dialogue State Tracking — giữ, sửa, xóa và đo JGA theo lượt

[Notebook](../phases/05-nlp-foundations-to-advanced/29-dialogue-state-tracking/notebook/29-dialogue-state-tracking.ipynb) · [Tài liệu](../phases/05-nlp-foundations-to-advanced/29-dialogue-state-tracking/docs/en.md) · [Code gốc](../phases/05-nlp-foundations-to-advanced/29-dialogue-state-tracking/code/main.py)

### Nội dung lý thuyết

**Mục tiêu:** áp dụng delta KEEP/SET/CLEAR/DONTCARE; chuẩn hóa slot, xử lý correction/options; rollback update sai; đo JGA từng lượt và slot accuracy.



DST giữ mục tiêu người dùng dưới dạng slot-value. Slot không nhắc phải KEEP; correction SET ghi đè; CLEAR xóa yêu cầu; DONTCARE khác chưa biết. Schema-valid state chưa bảo đảm đúng ý người dùng. Closed-set slots cần ontology; tên/giờ là open-form nhưng vẫn cần normalization/validation.

JGA là tỷ lệ lượt có mọi slot đúng, không phải chỉ trạng thái cuối dialogue. Slot accuracy có thể cao trong khi JGA thấp vì một lỗi đủ làm lượt sai. Cần giữ inheritance giữa lượt, log delta và phiên bản schema; không được đặt tất cả trường thiếu thành null.

Notebook có rule extractor trong miền nhà hàng, fixture được annotation theo từng lượt. Lựa chọn “option” từ system là dữ liệu cục bộ, không có booking thật hoặc LLM sinh state.

### State và giao thức cập nhật

Schema v1 có cuisine/area/price/people/time. KEEP không có trường trong delta; SET ghi đè; CLEAR→None; DONTCARE→any. Extractor nhận correction, phủ định giá trị cũ, giờ am/pm và lựa chọn từ system fixture. Validate toàn delta trước apply; input không mutate, patch sai rollback toàn bộ.

### Kết quả từng lượt

Ba dialogue/18 lượt có gold delta viết tay. Baseline hỗ trợ bốn slot nên so projection bốn slot, own báo thêm năm slot.
| Metric | Giá trị |
|---|---|
| own_jga4 | 1.0000 |
| baseline_jga4 | 0.8333 |
| own_jga5 | 1.0000 |
| own_slot_accuracy5 | 1.0000 |

Baseline bốn slot đúng 15/18, own 18/18. Wrapper sắp area để loại hash-seed tie, không sửa source. Code gốc in 3/3 trạng thái cuối dialogue, khác turn-level JGA; lỗi tạm thời vẫn có thể gây action sai trước khi state cuối đúng.

### Probe và giới hạn

Option thứ hai chọn italian/west; 12 am→00:00, 12 pm→12:00; clear cuisine khác any cuisine. Số người 0/bool, giờ sai, unknown slot bị từ chối. Patch north + 0 people không cập nhật area một nửa.

Ethiopian cuisine ngoài ontology không được nhận ra: delta rỗng/state giữ nguyên dù user muốn đổi. Schema vẫn valid nhưng intent chưa được hiểu, cần handoff/clarification khi xây ứng dụng thật. Điểm hoàn hảo thuộc bộ test hẹp correction/clear; chưa MultiWOZ, nhiều domain, ASR hoặc booking thật.

**Giới hạn riêng:** Rule-based, ba dialogue/18 lượt và vài probe; chưa LLM DST, MultiWOZ, nhiều domain, ASR, free-form tên hoặc ambiguous reference tổng quát. Không thực hiện booking.

## 15. Mạch kiến thức và nhận xét chung

Ba nhánh liên hệ nhau:

1. **Biểu diễn và tìm bằng chứng:** Unicode/tokenizer → embedding → chunking → retrieval. Sai đơn vị hoặc ranh giới có thể làm mất evidence trước khi trả lời.
2. **Chuẩn hóa tri thức:** mention → coreference → linking → relation extraction → canonical graph. Mỗi tầng có precision/recall riêng; lỗi đầu vào truyền tới query đồ thị.
3. **Hội thoại và kiểm chứng:** router → DST → schema/confirmation → tools → verified outcome → evaluation. Hợp schema chưa chắc đúng intent hoặc đã thực hiện hành động.

```mermaid
flowchart TD
    A["Unicode và tokenizer"] --> B["Embedding và chunking"]
    B --> C["Truy xuất context"]
    D["Mention và coreference"] --> E["Entity linking"]
    E --> F["Quan hệ có provenance và KG"]
    F --> C
    C --> G["Answer và atomic claims"]
    G --> H["NLI và đánh giá"]
    I["Hội thoại"] --> J["Router và DST"]
    J --> K["Schema, confirmation và tools"]
    K --> L["Kết quả xác minh"]
    L --> H
```

### Nguyên tắc rút ra

- **Membership khác correctness:** token hợp grammar, JSON hợp schema, ID thuộc KB hoặc tên có trong source đều chưa đủ đúng nghĩa.
- **Tách các tầng đánh giá:** detection khác clustering, candidate recall khác disambiguation, evidence coverage khác answer quality, retrieval khác reasoning, slot accuracy khác JGA.
- **Giữ đúng đơn vị:** byte/character/whitespace-word/model token không thay nhau; cắt hash/SVD không chứng minh Matryoshka.
- **Đo chi phí cùng chất lượng:** overlap tăng index, parent tăng context, multi-vector tăng storage/scoring. Cần cùng budget hoặc công bố chênh lệch.
- **Điểm tổng che lỗi:** B³ singleton, judge mean, FAQ accuracy hoặc JGA miền hẹp đều cần đọc case sai/giới hạn.
- **Từ chối rõ ràng:** OOV, alias thiếu, ambiguous antecedent, dead-end grammar, invalid patch hoặc parse lỗi không nên biến thành kết quả tự tin.

## 16. Kiểm tra và tái chạy

| Bài | Cell | Code cell | Execution count | Kiểm tra có tên | Code mẫu |
|---|---|---|---|---|---|
| 17 | 12 | 5 | 1–5 | 10 | Exit 0 |
| 18 | 12 | 5 | 1–5 | 10 | Exit 0 |
| 19 | 12 | 5 | 1–5 | 15 | Exit 0 |
| 20 | 12 | 5 | 1–5 | 12 | Exit 0 |
| 21 | 12 | 5 | 1–5 | 10 | Exit 0 |
| 22 | 12 | 5 | 1–5 | 10 | Exit 0 |
| 23 | 12 | 5 | 1–5 | 24 | Exit 0 |
| 24 | 12 | 5 | 1–5 | 11 | Exit 0 |
| 25 | 12 | 5 | 1–5 | 10 | Exit 0 |
| 26 | 12 | 5 | 1–5 | 11 | Exit 0 |
| 27 | 12 | 5 | 1–5 | 14 | Exit 0 |
| 28 | 12 | 5 | 1–5 | 13 | Exit 0 |
| 29 | 12 | 5 | 1–5 | 16 | Exit 0 |

Tổng **13 notebook, 65 code cell và 166 kiểm tra có tên thành công**. Không có output error; nbformat schema hợp lệ. Phần G từng notebook lưu kết quả/nhận xét từ output thực.

Kiểm tra scripts/audit_lessons.py --phase 5 báo **29 bài, 0 vấn đề**. Đây là kiểm tra cấu trúc, không thay đánh giá chất lượng mô hình.

### Cách chạy

Mở notebook bằng kernel Python môi trường ảo repo, chọn **Restart Kernel → Run All**. Các notebook độc lập, không đọc output bài trước. Không cần GPU, API key hoặc tải model/dataset. Ví dụ PowerShell từ repo root:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 phases/05-nlp-foundations-to-advanced/17-chatbots-rule-to-neural/notebook/17-chatbots-rule-to-neural.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 phases/05-nlp-foundations-to-advanced/29-dialogue-state-tracking/notebook/29-dialogue-state-tracking.ipynb
.\.venv\Scripts\python.exe scripts/audit_lessons.py --phase 5
```

Đổi đường dẫn để chạy bài 18–28. Các kiểm tra ở cell E dừng khi vi phạm. Ứng dụng dùng stdlib/NumPy; Jupyter/nbformat/nbclient là công cụ authoring/thực thi. Không thêm dependency ứng dụng ngoài allowlist — **stays stdlib-first for educational clarity.**

## 17. Giới hạn chung và hướng mở rộng

Corpus, annotations, KB, dialogue và judge payload nhỏ, tự soạn: phù hợp kiểm tra cơ chế và lỗi biên, không đại diện traffic hoặc benchmark. Logistic multilingual thực sự học classifier nhưng alignment dictionary có sẵn; SVD học mô hình tuyến tính nhưng không phải semantic transformer; NLI/coref/DST chủ yếu theo luật.

Chưa chạy chatbot LLM, XLM-R, tokenizer pretrained, NLI neural, SPLADE/ColBERT, coref neural, BLINK/GENRE, REBEL, RAGAS/DeepEval/G-Eval, LongBench/RULER/MRCR chính thức hoặc MultiWOZ. Synthetic correlation không chứng minh judge khớp người thật; simulator không xác nhận capacity model.

Hướng mở rộng:

- Thêm dữ liệu tách dev/test và nhiều seed, giữ paraphrase/ngoài miền/ambiguous/NIL.
- Đối chiếu implementation metric/tokenizer với công cụ chuẩn trong môi trường dependency được phép.
- Đo retrieval/chunking cùng index/context budget; thêm citation và answer-level evaluation.
- Annotation độc lập và đo đồng thuận người chấm cho NLI/coref/KG/judge.
- Sau baseline, thử model thật và ghi version, rubric/prompt, dữ liệu, latency, failure rate.
- Thử dialogue nhiều domain, reference tới lựa chọn cũ và giá trị ngoài ontology.

## 18. Kết luận

Mười ba bài cuối Phase 05 cho thấy NLP ứng dụng là chuỗi quyết định có trạng thái và bằng chứng. Tokenizer quyết định biểu diễn; embedding/chunking quyết định nguồn được tìm; coreference/linking/RE quyết định danh tính/quan hệ; router/DST/schema quyết định điều hệ thống định làm; evaluation đối chiếu kết quả.

Thực hành có cả cải thiện và thất bại: few-shot giúp slang, FSM giữ format, grammar giảm lỗi vai trò; sparse vẫn thắng SVD ở bộ nhỏ, parent giảm coverage khi bị cắt context, singleton che lỗi trong B³, prior mạnh chọn nhầm entity, valid schema vẫn có thể sai nghĩa.

Điều cần giữ là nêu đúng điều đã được kiểm chứng: cơ chế có chạy đúng không, metric đo gì, dữ liệu nào tạo số đó và còn thiếu điều kiện nào trước khi kết luận về hệ thống thật.

## Tài liệu tham khảo

Nguồn chính là docs/en.md và code/main.py từng bài, liên kết ở đầu mục. Notebook lưu implementation thực hành và output. Báo cáo không sao chép leaderboard, giá dịch vụ hoặc khẳng định sản phẩm hiện hành chưa kiểm tra.
