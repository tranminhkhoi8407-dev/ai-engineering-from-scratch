# Báo cáo học tập tuần 4 — Mô hình sinh chuỗi và đánh giá đầu ra NLP

**Chương trình:** AI Engineering from Scratch — Phase 05: NLP — Foundations to Advanced  
**Phạm vi:** Bài 09–12: Sequence-to-Sequence Models, Attention Mechanism, Machine Translation, Text Summarization  
**Ngày thực hiện và kiểm tra:** 08/11/2026  
**Môi trường:** Python 3.12.10, NumPy 2.5.4, PyTorch 2.14.1+cpu; kernel Python trong môi trường ảo của repo.

## 1. Mục tiêu và phạm vi

Tuần học này chuyển từ biểu diễn, phân loại và xử lý chuỗi ở tuần trước sang bài toán **sinh một chuỗi đầu ra từ một chuỗi đầu vào**. Hai nền tảng kiến trúc là Seq2Seq và attention; hai ứng dụng tiếp theo là dịch máy và tóm tắt. Nội dung không chỉ nghiên cứu cách tạo đầu ra mà còn xem cách đánh giá: mô hình có nhớ nguồn không, metric đo điều gì, và tại sao điểm cao chưa đủ khẳng định nội dung đúng.

Mỗi bài có notebook tự chứa, gồm lý thuyết, chạy code tham khảo, thực hành tự viết, kiểm tra và diễn giải kết quả. Cả bốn notebook đã chạy từ kernel mới và lưu output. GRU ở bài 09–10 được huấn luyện thật trên chuỗi ký hiệu tổng hợp. Bài 11 dùng ứng viên dịch viết sẵn để nghiên cứu metric; bài 12 chạy tóm tắt extractive trên năm văn bản tự soạn. Các ví dụ sai dùng để kiểm tra factuality được ghi rõ là probe đặt tay.

| Bài | Notebook | Tài liệu | Trọng tâm |
|---|---|---|---|
| 09 | [09-sequence-to-sequence.ipynb](../phases/05-nlp-foundations-to-advanced/09-sequence-to-sequence/notebook/09-sequence-to-sequence.ipynb) | [Seq2Seq](../phases/05-nlp-foundations-to-advanced/09-sequence-to-sequence/docs/en.md) | Encoder–decoder, teacher forcing, copy task, greedy/beam |
| 10 | [10-attention-mechanism.ipynb](../phases/05-nlp-foundations-to-advanced/10-attention-mechanism/notebook/10-attention-mechanism.ipynb) | [Attention](../phases/05-nlp-foundations-to-advanced/10-attention-mechanism/docs/en.md) | Bahdanau/Luong, mask, multi-head, đối chứng có huấn luyện |
| 11 | [11-machine-translation.ipynb](../phases/05-nlp-foundations-to-advanced/11-machine-translation/notebook/11-machine-translation.ipynb) | [Dịch máy](../phases/05-nlp-foundations-to-advanced/11-machine-translation/docs/en.md) | BLEU, chrF, bảo toàn nội dung, round-trip |
| 12 | [12-text-summarization.ipynb](../phases/05-nlp-foundations-to-advanced/12-text-summarization/notebook/12-text-summarization.ipynb) | [Tóm tắt](../phases/05-nlp-foundations-to-advanced/12-text-summarization/docs/en.md) | TextRank, MMR, ROUGE, tính đúng sự thật |

## 2. Bài 09 — Sequence-to-Sequence Models

### 2.1. Lý thuyết encoder–decoder

Một bộ phân loại nhận chuỗi token và trả một nhãn. Seq2Seq nhận chuỗi nguồn và trả chuỗi đích có thể khác độ dài hoặc vocabulary. Dịch, tóm tắt và viết lại câu đều có thể được biểu diễn theo dạng này.

**Encoder** đọc nguồn để tạo biểu diễn. **Decoder** dùng biểu diễn nguồn và tiền tố đầu ra để dự đoán token tiếp theo. Trong phiên bản GRU không attention, hidden state cuối của encoder khởi tạo hidden state decoder. Nguồn có shape (batch, source_length); embedding có shape (batch, source_length, embedding_dim). Encoder một lớp trả mọi states (batch, source_length, hidden_dim) và hidden cuối (1, batch, hidden_dim). Nguồn dài hơn nhưng hidden cuối vẫn cùng kích thước.

Ba token đặc biệt có nhiệm vụ khác nhau:

- **BOS:** bắt đầu giải mã, là đầu vào bước đầu.
- **EOS:** kết thúc chuỗi, là token mô hình phải học sinh.
- **PAD:** căn độ dài batch; thường không tham gia loss.

Mô hình tự hồi quy phân rã xác suất chuỗi thành tích các xác suất token:

$$
P(y_{1:U}\mid x)=\prod_{t=1}^{U}P(y_t\mid y_{<t},x).
$$

Huấn luyện tăng xác suất token đúng, tương đương giảm negative log-likelihood:

$$
\mathcal L=-\sum_{t:y_t\ne PAD}\log P(y_t\mid y_{<t},x).
$$

Code thực hành dùng cross-entropy trung bình trên các token hợp lệ, gồm EOS. Vì vậy biết dừng đúng cũng là mục tiêu học, không chỉ là điều kiện dừng được đặt bên ngoài.

### 2.2. Teacher forcing và exposure bias

Với target [y1, y2, EOS], đầu vào decoder khi train là [BOS, y1, y2]. Đầu vào và nhãn phải dịch đúng một bước để mô hình dự đoán tương lai, không nhìn trực tiếp token cần đoán.

Teacher forcing cấp token thật ở bước trước. Các bước sau vẫn nhận ngữ cảnh đúng dù bước đầu dự đoán sai. Khi inference, decoder phải dùng chính token vừa sinh; lỗi đầu có thể dẫn tới tiền tố lạ và lỗi tích lũy. Đây là khoảng cách thường được gọi là exposure bias.

Probe đặt tay có target A, B, EOS. Teacher-forced argmax trả X, B, EOS; free-running trả X, EOS. Teacher forcing vẫn được cấp A ở bước sau, còn free-running theo X. Scheduled sampling trộn token thật và tự sinh để luyện hồi phục, nhưng không bảo đảm giải quyết mọi khác biệt train/inference.

### 2.3. Nút thắt context và giới hạn code mẫu

Decoder không attention phải phục hồi thông tin nguồn thông qua vector có số chiều cố định. Giữ chi tiết và thứ tự khó hơn khi nguồn dài. Đây là động lực cho attention, không phải định lý có một độ dài cố định mà mọi GRU đều thất bại.

Code mẫu không huấn luyện GRU. Hàm simulate_copy_accuracy tạo embedding ngẫu nhiên, cộng dồn context với hệ số quên 0.85 rồi so điểm chuỗi đúng và chuỗi ngẫu nhiên. Output tại độ dài 5, 10, 20, 40, 80 lần lượt là **89%, 83%, 69%, 53%, 51%**.

Các tỷ lệ này là tần suất thắng phép so điểm, không phải copy-token accuracy. Tham số epochs/n_train không tham gia cập nhật trọng số. Notebook vì vậy bổ sung thực nghiệm huấn luyện thật, tách khỏi mô phỏng trên.

### 2.4. Thiết kế copy task và metric

Copy task yêu cầu đầu ra bằng đầu vào, kèm EOS. Dữ liệu có tám ký hiệu nội dung và ba ID riêng cho PAD/BOS/EOS. Mỗi độ dài có 512 chuỗi train và 128 chuỗi test không trùng; mỗi độ dài dùng một mô hình riêng.

Cấu hình chung: embedding 24, hidden 48, batch 32, 600 bước train, Adam learning rate 0.005, teacher forcing 1.0, gradient clipping 1.0. Chạy CPU một thread với seed cố định và chế độ deterministic; không chọn checkpoint theo test.

- **Teacher token accuracy:** test được cấp tiền tố target thật.
- **Free token accuracy:** độ chính xác token nội dung khi sinh greedy.
- **EOS accuracy:** EOS có ở đúng vị trí cuối target.
- **Exact match:** nội dung và vị trí EOS đều đúng.

### 2.5. Kết quả và phân tích

| Độ dài | Train minibatch loss đầu → cuối | Teacher token | Free token | EOS | Exact match |
|---|---:|---:|---:|---:|---:|
| 5 | 2.4026 → 0.0338 | 0.938 | 0.889 | 0.953 | 0.688 |
| 10 | 2.4009 → 0.4769 | 0.702 | 0.466 | 0.977 | 0.031 |
| 20 | 2.3848 → 1.3416 | 0.438 | 0.245 | 0.961 | 0.000 |

Loss là loss minibatch ghi ở đầu/cuối train, không phải test loss. Tại L=10, free token accuracy 0.466 nhưng exact match chỉ 0.031, tức 4/128 chuỗi hoàn toàn đúng. Vài lỗi token đã đủ làm hỏng cả chuỗi.

Chênh teacher/free token tại L=10 khoảng 0.236, phù hợp với tác động tiền tố tự sinh. Tuy nhiên teacher accuracy cũng chỉ 0.702: lỗi không chỉ đến từ exposure bias, mà còn từ khả năng học và truy hồi nguồn.

Ở L=20, EOS accuracy 0.961 nhưng exact match bằng 0. Mô hình thường học được vị trí dừng dù không sao chép đúng nội dung. Cùng số bước nhưng khác độ dài cũng khác số token train và độ khó; một seed chưa tách riêng mọi nguyên nhân. Đây không phải thí nghiệm ngoại suy cùng một mô hình từ L ngắn sang L dài.

### 2.6. Greedy và beam search

Greedy chọn token tốt nhất cục bộ. Beam search giữ k tiền tố theo tổng log-probability. Probe có hai nhánh cùng độ dài, không có nhiễu do length penalty:

| Cách giải mã | Chuỗi chọn | Xác suất |
|---|---|---:|
| Greedy / beam-1 | a, EOS | 0.6 × 0.4 = 0.24 |
| Beam-2 | b, EOS | 0.4 × 0.9 = 0.36 |

Beam-2 giữ được b dù xác suất token đầu thấp hơn a. Kết quả chứng minh một trường hợp tránh lựa chọn cục bộ sai; beam hữu hạn không bảo đảm tối ưu toàn cục hoặc bản dịch đúng nghĩa.

## 3. Bài 10 — Attention Mechanism

### 3.1. Context thay đổi theo bước giải mã

Attention giữ mọi encoder state. Mỗi query chấm điểm các vị trí, chuẩn hóa score rồi lấy tổng value có trọng số:

$$
e_{t,i}=score(q_t,h_i),\qquad
\alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_j\exp(e_{t,j})},\qquad
c_t=\sum_i\alpha_{t,i}h_i.
$$

Query biểu thị thông tin đang cần; key để so mức phù hợp; value để tổng hợp. Trong ví dụ cổ điển, encoder states có thể là cả key lẫn value. Context đổi theo từng bước thay vì luôn là hidden cuối.

| Tensor | Shape một query | Ý nghĩa |
|---|---|---|
| Query | (d_s,) | State tìm thông tin |
| Encoder states | (T_enc, d_h) | Bộ nhớ nguồn |
| Scores / weights | (T_enc,) | Một giá trị mỗi vị trí |
| Context | (d_h,) | Tổng value có trọng số |

### 3.2. Luong và Bahdanau

Luong dot tính \(q^\top h_i\), cần hai vector cùng số chiều. Luong general tính \(q^\top Wh_i\), cho phép khác chiều qua ma trận W có shape (d_s, d_h).

Bahdanau additive dùng:

$$
e_i=v^\top\tanh(W_aq+U_ah_i).
$$

Hai phép chiếu đưa query/state về cùng chiều attention; v biến vector kết hợp thành score vô hướng. Thực hành chạy general/additive với query hai chiều và encoder state ba chiều.

Bahdanau thường dùng state decoder trước cập nhật; Luong dùng state vừa cập nhật. Mô hình huấn luyện ở notebook dùng Luong dot sau GRU, concat context trước linear head và không dùng input feeding. Quy ước giữ thống nhất trong train/inference.

### 3.3. Softmax, mask và ổn định số

Softmax trừ max score trước khi lấy mũ để giảm overflow. PAD không chứa nội dung thật nên phải có weight bằng 0. Mask được áp trước softmax; hàng bị mask toàn bộ được từ chối bằng lỗi rõ ràng.

Probe thêm PAD state [100,100,100]:

| Trường hợp | Weights xấp xỉ | Context xấp xỉ |
|---|---|---|
| Không mask | [0,0,0,1] | [100,100,100] |
| Có mask | [0.4643,0.3051,0.2306,0] | [0.640,0.360,0.193] |

Bỏ mask khiến PAD hút gần hết xác suất. Có mask, context khớp chuỗi không PAD. Notebook kiểm tra thêm batch có độ dài hợp lệ khác nhau và tổng weight mỗi hàng bằng 1. Mask là điều kiện tính đúng, không chỉ là tối ưu hiệu năng.

### 3.4. Multi-head và liên hệ Transformer

Scaled dot-product chia score cho căn chiều key. Multi-head chiếu Q/K/V, chia feature thành nhiều head, tính attention từng head rồi ghép và chiếu output.

Thực hành dùng batch 2, ba query, năm key/value, chiều model 8 và hai head. Output có shape (2,3,8); weights từng head có shape (2,2,3,5). NumPy và PyTorch dùng cùng projection, float64, dropout 0 và chế độ eval.

| Đại lượng đối chiếu | Sai số tuyệt đối lớn nhất |
|---|---:|
| Output NumPy/PyTorch | khoảng 1.04 × 10⁻¹⁶ |
| Attention weights | khoảng 1.11 × 10⁻¹⁶ |
| Một head/scaled dot trực tiếp | 0 trong lần chạy |

Đây là đối chiếu giá trị, không chỉ shape. Cross-attention nối hai chuỗi; self-attention lấy Q/K/V từ cùng chuỗi với các projection có thể khác. GRU có attention vẫn tuần tự, chưa trở thành Transformer.

### 3.5. Đối chứng có huấn luyện

Notebook tự train lại baseline và attention, không đọc output bài 09. Data, seed, batch, optimizer và 600 bước giống nhau; embedding/GRU cùng khởi tạo. Head attention lớn hơn vì nhận vector concat, là một giới hạn của đối chứng.

| L | Baseline free token | Attention free token | Baseline exact | Attention exact |
|---|---:|---:|---:|---:|
| 10 | 0.466 | 0.996 | 0.031 | 0.992 |
| 20 | 0.245 | 0.828 | 0.000 | 0.500 |

Ở L=10, attention đạt 127/128 chuỗi đúng hoàn toàn so với baseline 4/128. Ở L=20, attention đạt 64/128 so với baseline 0/128. Kết quả hỗ trợ lợi ích của đường truy cập trực tiếp encoder states trong copy task này.

Attention vẫn có giới hạn: ở L=20 teacher accuracy 0.968 nhưng free token còn 0.828; EOS accuracy attention là 0.625 so với baseline 0.961. Baseline thường dừng đúng nhưng sai nội dung; attention sao chép tốt hơn nhưng vẫn có lỗi sinh/dừng. Một seed trên dữ liệu tổng hợp chưa đủ kết luận tổng quát.

### 3.6. Giới hạn giải thích weight

Weight attention mô tả cách tổng hợp value trong forward pass. Weight lớn chưa chứng minh token là nguyên nhân duy nhất của dự đoán hoặc “lý do suy nghĩ”. Kết luận nhân quả cần ablation/counterfactual. Các bảng weight dùng để kiểm tra phép tính, không thay đánh giá ngữ nghĩa.

## 4. Bài 11 — Machine Translation

### 4.1. Pipeline dịch máy và yêu cầu chất lượng

Dịch máy phải giữ nghĩa qua khác biệt trật tự, hình thái, thành ngữ và độ dài. Dữ liệu song song cung cấp cặp nguồn–đích. Pipeline gồm tokenize/subword, encode, decode với cross-attention, dừng EOS và detokenize. Tokenizer, checkpoint và mã ngôn ngữ phải tương ứng nhau.

Đầu ra cần được xem theo nhiều tiêu chí: giữ nội dung, đúng ngôn ngữ, tên và số, thuật ngữ, văn phong, không bỏ sót hoặc thêm dữ kiện. Fluency hay model-score cao chưa xác nhận các điều kiện này.

### 4.2. BLEU: clipped precision và brevity penalty

BLEU đo trùng n-gram với reference. Số lần khớp bị chặn theo số lần xuất hiện reference; lặp một từ nhiều lần không tạo vô hạn match:

$$
p_n=\frac{\sum_g\min(count_h(g),count_r(g))}{\sum_g count_h(g)}.
$$

Các precision kết hợp bằng trung bình nhân; BP phạt đầu ra ngắn:

$$
BP=\begin{cases}1&c\ge r\\\exp(1-r/c)&0<c<r\\0&c=0\end{cases},
\qquad BLEU=100\,BP\,\exp\left(\frac1N\sum_n\log p_n\right).
$$

Không smoothing, chỉ một p_n bằng 0 làm BLEU bằng 0. Câu một token bonjour trùng hoàn toàn nhận 0 với fixed-order BLEU-4 vì không có 2/3/4-gram; effective order chỉ xét bậc tồn tại nên nhận 100.

**Corpus BLEU khác trung bình sentence BLEU.** Probe hai cặp cho trung bình câu 50.916 nhưng corpus 56.472: corpus gộp count/độ dài trước khi tính. Khi báo cáo phải công bố tokenizer, normalization, smoothing, order và cách gộp.

### 4.3. chrF và giới hạn overlap

chrF dùng character n-gram để tính precision/recall và F-score, hữu ích khi có phần ký tự chung hoặc biến thể hình thái. Phiên bản tự cài xét bậc 1–6, beta 2, lowercase, bỏ khoảng trắng và effective order.

Đây là scorer minh họa, không phải output chuẩn SacreBLEU. Tokenizer theo khoảng trắng ở tiếng Việt gần âm tiết hơn từ. Score chỉ được so trong cùng cấu hình, không dùng ngưỡng “BLEU tốt” phổ quát hoặc so trực tiếp với paper.

### 4.4. Kết quả sáu ứng viên viết sẵn

Nguồn, reference và candidate được soạn để cô lập hành vi metric. Phần này không gọi model pretrained hoặc API dịch.

| Trường hợp | BLEU-4 | chrF minh họa | BP | Nội dung cần lưu ý |
|---|---:|---:|---:|---|
| Exact | 100.000 | 100.000 | 1.000 | Trùng reference |
| Polarity | 82.424 | 85.135 | 1.000 | Đổi “không” thành “đã”, đảo ý |
| Paraphrase | 0.000 | 32.472 | 1.000 | Gần nghĩa, cách diễn đạt khác |
| Off-target | 0.000 | 8.190 | 0.931 | Giữ nguyên tiếng Anh |
| Numbers/placeholders | 48.327 | 61.003 | 1.000 | 25→250; folder→directory |
| Truncated | 13.534 | 44.282 | 0.135 | Mất phần cuối |

Polarity là phản ví dụ quan trọng: một token bị đổi nhưng BLEU vẫn 82.424, trong khi ý “không chấp thuận” đã thành “đã chấp thuận”. Ngược lại, paraphrase có BLEU-4 bằng 0 dù nội dung gần tương đương; sắc thái vẫn cần người đọc xác nhận. BP chỉ thấy độ dài, không biết ứng viên bỏ dữ kiện hay điều kiện nào.

### 4.5. Surface gate và giới hạn round-trip

Notebook dùng luật so số viết bằng chữ số, placeholder, dấu hiệu phủ định và một tập từ gợi ý tiếng Việt. Luật phát hiện lỗi số/placeholder, cảnh báo polarity/off-target trong bộ ví dụ. Nhưng truncated không bị gắn cờ: “không có cảnh báo bề mặt” chưa đủ suy ra bản dịch đầy đủ.

Bộ lọc không phải language-ID học được, không xử lý đủ đổi cách viết số, double negation hoặc paraphrase. Adequacy và semantic fidelity cần kiểm tra riêng.

Probe round-trip dùng hai bảng tra cố ý sai: tiếng Anh phủ định → tiếng Việt khẳng định → trở về nguyên văn tiếng Anh. Exact match vòng về bằng True nhưng bước giữa sai ý. Đây là phản ví dụ logic, không phải lỗi NLLB quan sát được. Round-trip hữu ích để tìm bất thường nhưng lỗi tương quan hai chiều có thể che nhau, nên không đủ làm tiêu chuẩn duyệt bản dịch.

## 5. Bài 12 — Text Summarization

### 5.1. Extractive và abstractive

Extractive chọn câu nguyên văn: dễ truy bằng chứng, giảm nguy cơ thêm dữ kiện nhưng có thể lặp, bỏ điều kiện hoặc làm hiểu sai do mất ngữ cảnh. Abstractive sinh cách diễn đạt mới: có thể nén/tổng hợp nhưng có nguy cơ thay tên, số, phủ định hoặc quan hệ.

Cần đánh giá riêng mức bao phủ, liên kết và hỗ trợ từ nguồn. Notebook thực thi extractive; ứng viên factuality đặt tay, không phải output BART/LLM.

### 5.2. TextRank trên đồ thị câu

Mỗi câu là node, cạnh là độ tương tự. Code tự cài TF-IDF smoothing, chuẩn hóa L2, cosine không âm và bỏ self-loop. PageRank phân phối điểm theo liên kết:

$$
r_{new}=(1-d)\mathbf1/N+dP^\top r,\qquad d=0.85.
$$

Câu kết nối mạnh với các câu quan trọng có thể đạt điểm cao. Sau top-k, sắp lại theo vị trí nguồn để giữ mạch đọc. Node không có cạnh ra là dangling; thay hàng của nó bằng phân phối đều để giữ khối lượng xác suất. Đồ thị ba node cô lập được kiểm tra cho phân phối [1/3,1/3,1/3].

### 5.3. MMR và đánh đổi liên quan/đa dạng

Centrality có thể chọn nhiều câu lặp ý. MMR phạt độ tương tự với các câu đã chọn:

$$
MMR(i)=\lambda relevance(i)-(1-\lambda)\max_{j\in S}similarity(i,j).
$$

Thực hành chuẩn hóa relevance theo max và dùng lambda 0.55 cố định. MMR không trực tiếp tối ưu ROUGE/factuality. Một câu đa dạng hơn có thể thêm thông tin nhưng bỏ câu chứa tên chủ thể hoặc cụm reference; vì vậy không được mặc định thêm MMR luôn tốt hơn.

### 5.4. ROUGE-N và ROUGE-L

ROUGE-1/2 đếm trùng unigram/bigram. Với overlap clipped:

$$
P=\frac{overlap}{|candidate|},\quad R=\frac{overlap}{|reference|},\quad
F_1=\frac{2PR}{P+R}.
$$

Chỉ báo recall có thể thưởng summary dài giữ nhiều token reference dù thiếu cô đọng. Notebook báo P/R/F1; code mẫu in ROUGE-1=0.381, ROUGE-2=0.150 là recall, không phải F1 của thực hành.

ROUGE-L dùng longest common subsequence. Đảo a b c d thành d c b a vẫn có R1-F1=1.0 nhưng RL-F1=0.25, vì thứ tự chung dài nhất chỉ một token. Scorer lowercase, regex chữ/số, không stemming; ROUGE-L tính trên chuỗi gộp, không phải ROUGE-Lsum theo câu.

### 5.5. Thiết kế và kết quả trên năm văn bản

Năm bài tự soạn về thư viện, robot, câu lạc bộ lập trình, cảm biến tưới và triển lãm ảnh; mỗi bài sáu câu và một reference. Cố ý có cụm chủ đề lặp ở đầu để quan sát centrality.

Lead-3 lấy ba câu đầu; TextRank lấy top-3; MMR thêm phạt trùng ý, cùng k=3. Không chọn lambda theo reference. Tỷ lệ độ dài là số token summary/source. Macro là trung bình F1 năm bài, không tuyên bố corpus ROUGE chuẩn.

| Phương pháp | Macro R1-F1 | Macro R2-F1 | Macro RL-F1 | Tỷ lệ độ dài trung bình |
|---|---:|---:|---:|---:|
| Lead-3 | 0.3274 | 0.1529 | 0.2707 | 0.5078 |
| TextRank | 0.3189 | 0.1529 | 0.2707 | 0.5078 |
| TextRank+MMR | 0.3028 | 0.1265 | 0.2459 | 0.5037 |

TextRank không vượt Lead-3; MMR không cải thiện score trên bộ này. Với robot, TextRank chọn [0,1,2], MMR chọn [1,2,4]: thêm câu người giám sát nhưng mất câu nêu Orion Lab, RL-F1 giảm khoảng 0.298→0.174.

Với cảm biến, cả ba vẫn chọn cụm chủ đề đầu, bỏ số liệu 500→350 liters và giới hạn thử hai tuần. Đồ thị giống từ vựng có thể ưu tiên chủ đề lặp thay dữ kiện hiếm quan trọng. Đây là kết quả của dữ liệu nhỏ/cấu hình, không kết luận MMR kém nói chung.

PageRank hội tụ sau 21–31 vòng, residual dưới 10⁻¹⁰ và tổng điểm 1. Hội tụ xác nhận thuật toán tính ổn định, không tự chứng minh summary tốt.

### 5.6. Factuality: cùng từ chưa chắc cùng mệnh đề

Nguồn probe: “Orion Lab rejected the 25 million grant. Mira approved the separate 2 million grant.” Reference giữ mệnh đề đầu.

| Ứng viên | R1-F1 | Entity mới | Số mới | Nhận xét |
|---|---:|---|---|---|
| Faithful | 1.000 | Không | Không | Giữ đúng mệnh đề |
| Entity-swap | 0.857 | Vega Lab | Không | Đổi tên |
| Number-drift | 0.857 | Không | 250 | Đổi giá trị |
| Relation-flip | 0.857 | Không | Không | rejected→approved |

Bộ lọc gắn cờ entity-swap/number-drift, nhưng relation-flip lọt vì Orion Lab, 25 và approved đều có trong nguồn. Tuy nhiên approved thuộc mệnh đề Mira, không phải Orion Lab. Sai nằm ở quan hệ, không chỉ sự có mặt token.

Muốn kiểm chứng cần đối chiếu mệnh đề nguồn–summary: chủ thể, hành động, đối tượng, số lượng, phủ định và điều kiện. Entity/số trùng nguồn hay ROUGE cao đều chưa đủ chứng nhận factuality.

## 6. Mạch kiến thức và nhận xét chung

Bài 09 cung cấp cấu trúc sinh chuỗi và giới hạn context cuối. Bài 10 thêm đường truy cập encoder states rồi kiểm tra bằng số và huấn luyện. Bài 11 nghiên cứu đánh giá bảo toàn nghĩa khi dịch; bài 12 nghiên cứu chọn/lược thông tin và factuality.

Ba nhận xét xuyên suốt:

1. **Metric phải gắn đúng quá trình tạo nó.** Tỷ lệ thắng phép so điểm khác copy accuracy; teacher accuracy khác free-running; ROUGE recall khác F1; corpus BLEU khác trung bình câu.
2. **Cơ chế đúng và chất lượng tốt cần kiểm tra riêng.** NumPy khớp PyTorch xác nhận phép tính; PageRank hội tụ xác nhận cập nhật điểm; cả hai chưa tự chứng minh chất lượng đầu ra ngôn ngữ.
3. **Kết quả không cải thiện vẫn có giá trị.** MMR không tăng ROUGE; attention chưa giải hết lỗi chuỗi dài/EOS; bộ lọc entity/số bỏ sót quan hệ. Các trường hợp này xác định giới hạn cần xử lý.

## 7. Kiểm tra và tái chạy

### 7.1. Trạng thái

| Notebook | Tổng cell | Code cell đã chạy | Nhóm kiểm tra | Code gốc |
|---|---:|---:|---:|---|
| Bài 09 | 12 | 5, execution count 1–5 | 8/8 | Exit code 0 |
| Bài 10 | 12 | 5, execution count 1–5 | 10/10 | Exit code 0 |
| Bài 11 | 12 | 5, execution count 1–5 | 11/11 | Exit code 0 |
| Bài 12 | 12 | 5, execution count 1–5 | 13/13 | Exit code 0 |

Tổng 42 nhóm kiểm tra thành công, gồm target shift, split không trùng, PAD loss, shape, mask, multi-head parity, metric biên, PageRank và các phản ví dụ. Không có cell lỗi trong output lưu; các notebook hợp lệ theo schema nbformat.

Kiểm tra cấu trúc Phase 05 bằng scripts/audit_lessons.py --phase 5 báo **29 bài, 0 vấn đề**. Kiểm tra này bổ sung cho thực thi notebook, không đánh giá thay chất lượng mô hình.

### 7.2. Cách chạy

Mở bằng kernel Python môi trường ảo repo, chọn **Restart Kernel → Run All**. Notebook tự tìm code tham khảo từ repo hoặc thư mục con. Bài 10 không phụ thuộc chạy bài 09 trước.

Từ thư mục gốc repo, dùng PowerShell:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 phases/05-nlp-foundations-to-advanced/09-sequence-to-sequence/notebook/09-sequence-to-sequence.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 phases/05-nlp-foundations-to-advanced/10-attention-mechanism/notebook/10-attention-mechanism.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 phases/05-nlp-foundations-to-advanced/11-machine-translation/notebook/11-machine-translation.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 phases/05-nlp-foundations-to-advanced/12-text-summarization/notebook/12-text-summarization.ipynb
```

Không cần GPU, API key hoặc tải model/dataset ngoài. Cơ chế thực hành dùng stdlib, NumPy và PyTorch đã có; Jupyter/nbformat/nbclient là công cụ tạo/chạy notebook. Không thêm dependency ứng dụng ngoài allowlist — **stays stdlib-first for educational clarity.**

## 8. Giới hạn và hướng mở rộng

Copy task có tám ký hiệu, dữ liệu tổng hợp và một seed. Nó minh họa ảnh hưởng độ dài và đường truy cập nguồn, không đo dịch/hiểu nghĩa thực tế. Cần thêm seed, dữ liệu rộng và đối chứng ngân sách/kiến trúc chặt hơn để kết luận tổng quát.

Metric tự cài có cấu hình công bố; ví dụ dịch, summary reference và probe đều tự soạn, không đại diện phân phối thật. Bộ lọc bề mặt không phải language-ID, NER hoặc entailment model.

Chưa thực hiện pretrained NLLB/mBART/BART, fine-tune corpus lớn, COMET, LLM judge hoặc benchmark CNN/DailyMail. Hướng tiếp là đối chiếu scorer với công cụ chuẩn trong môi trường nghiên cứu được phép, đánh giá tập có người gán nhãn và thêm rubric bao phủ dữ kiện/kiểm tra mệnh đề cho summary.

## 9. Kết luận

Tuần 4 xây dựng mạch kiến thức encoder–decoder → attention → dịch máy và tóm tắt. GRU context cố định gặp khó khi chuỗi dài; attention cải thiện copy task nhưng vẫn có lỗi sinh/dừng. Các probe cho thấy n-gram giống nhau chưa đủ giữ nghĩa và entity/số đúng chưa đủ giữ quan hệ.

Kỹ năng rút ra là thiết kế phép kiểm tra phù hợp với điều muốn kết luận: xem cơ chế, dữ liệu, cách sinh và metric; đọc lỗi cụ thể cạnh điểm tổng; ghi rõ phần đã chạy, mô phỏng và giới hạn.

## Tài liệu và artifact tham khảo

- [Code Seq2Seq](../phases/05-nlp-foundations-to-advanced/09-sequence-to-sequence/code/main.py) · [Prompt thiết kế](../phases/05-nlp-foundations-to-advanced/09-sequence-to-sequence/outputs/prompt-seq2seq-design.md)
- [Code Attention](../phases/05-nlp-foundations-to-advanced/10-attention-mechanism/code/main.py) · [Prompt kiểm tra shape](../phases/05-nlp-foundations-to-advanced/10-attention-mechanism/outputs/prompt-attention-shapes.md)
- [Code MT](../phases/05-nlp-foundations-to-advanced/11-machine-translation/code/main.py) · [Artifact đánh giá dịch](../phases/05-nlp-foundations-to-advanced/11-machine-translation/outputs/skill-mt-evaluator.md)
- [Code tóm tắt](../phases/05-nlp-foundations-to-advanced/12-text-summarization/code/main.py) · [Artifact chọn phương pháp](../phases/05-nlp-foundations-to-advanced/12-text-summarization/outputs/skill-summary-picker.md)
