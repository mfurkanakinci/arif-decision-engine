# ARIF Decision Engine

[English](#english) · [Türkçe](#türkçe) · [Small models / Küçük modeller](#small-decision-models) · [Benchmarks / Test sonuçları](#benchmarks)

[Built with Bilge](https://bilge.gov.tr/license) · [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license)

## English

ARIF Decision Engine is a Rust runtime for [ARIF Decision 1](https://huggingface.co/mfurkanakinci/ARIF-Decision-1) on the CPU. A single JSON request can contain several questions about the same Turkish passage. The engine scores all questions in one forward pass.

The Rust engine runs the entire model in a single OpenVINO graph. Inference requires no Python installation, separate adapter or remote service.

**Version 1.0.1** adds experimental `confidence` for multiple-choice, yes/no and ordinal questions. The model weights are unchanged. Each answer is selected before calibration, so the same scores give the same choice. Use the [matching model configuration](https://huggingface.co/mfurkanakinci/ARIF-Decision-1/blob/v1.0.1/config.json) with this engine.

### Small decision models

Five models with up to 1.3 billion parameters were evaluated on three Turkish tests. The last two columns report accuracy on the 394 law questions in TurkReason and the 308 in HakemBench. Both subsets also count toward the overall scores.

| Model | TurkReason | ARC-TR | HakemBench | TurkReason law | HakemBench law |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ARIF Decision 1** | **60.94%** | **41.50%** | **52.56%** | **78.17%** | **69.16%** |
| [BTX24 Bilge 1B](https://huggingface.co/BTX24/BTX24-Bilge-Embedding-1B-Decision-MLP-INT4-G32) | 44.63% | 30.32% | 46.01% | 71.07% | 63.64% |
| [Karpo Decision 0.8B](https://huggingface.co/MachinePulseAI/karpo-decision-0.8B) | 62.01% | 41.67% | 60.70% | 67.77% | 54.87% |
| [Kev 0.8B](https://huggingface.co/jaredpalmer/kev-0.8b) | 47.46% | 41.93% | 50.88% | 54.82% | 54.87% |
| [Laya-TR-Karar v2](https://huggingface.co/hayriyigit/laya-tr-karar) | 26.57% | 24.59% | 45.89% | 39.09% | 44.16% |

Kev was tested in Turkish without translation. Laya limits each option to 48 tokens. For BTX24, binary and ordinal answers were presented as labeled options.

### Example request

The following JSON request uses the fictional trail description from the model card. It asks which trail is flat, whether the forest trail is the hardest and how difficult the summit trail is. The input stays in Turkish.

```json
{
  "state": "Kıyı parkuru düz ve kolaydır. Orman parkuru orta zorluktadır. En zor parkur zirveye çıkar.",
  "questions": [
    {
      "question_type": "choice",
      "instructions": "Hangi parkur düzdür?",
      "options": ["Kıyı", "Orman", "Zirve"]
    },
    {
      "question_type": "noul",
      "instructions": "Orman parkuru en zor parkur mu?"
    },
    {
      "question_type": "score",
      "instructions": "Zirve parkurunun zorluk düzeyi nedir?",
      "options": ["Kolay", "Orta", "Zor"]
    }
  ]
}
```

`state` holds the shared passage. Each question goes in `instructions`. Optional descriptions in `option_descs` follow the same order as the options.

| Type | Options |
| --- | --- |
| `choice` | At least two options. This is the default when the type is omitted. |
| `noul` | Fixed order, `Hayır` (No) followed by `Evet` (Yes). The `options` field is optional. |
| `score` | Between 2 and 16 levels, ordered from lowest to highest. |

### Command line

Run the commands from the repository root on Linux x86-64 with stable Rust, Cargo, a C++17 compiler and Python 3. The Python package supplies OpenVINO headers and shared libraries for the build. Keep the library path set when running the engine.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install openvino==2026.5.1
export OPENVINO_HOME="$(.venv/bin/python -c 'import openvino, pathlib; print(pathlib.Path(openvino.__file__).parent)')"
export LD_LIBRARY_PATH="$OPENVINO_HOME/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --release --locked
cargo test --release --locked
```

Download the INT8 files and run the [example](examples/istek.json). If the 1.0.0 weights are already installed, only `config.json` needs to be replaced alongside the updated engine.

```bash
mkdir -p model
for file in arif.xml arif.bin tokenizer.json config.json
do
  curl -fL --retry 3 -o "model/$file" \
    "https://huggingface.co/mfurkanakinci/ARIF-Decision-1/resolve/v1.0.1/$file" || exit 1
done
target/release/bilge-decision decide --model model --threads 6 --input examples/istek.json
```

For repeated requests, `stream` loads the model once and reads one JSON object per line. One result or error is returned for each nonempty line.

```bash
target/release/bilge-decision stream --model model --threads 6 < examples/istekler.jsonl
```

### Response fields

The `answers` array follows the order of the questions.

| Field | Meaning |
| --- | --- |
| `question_type` | Type of question |
| `answer` | Text of the highest-scoring option |
| `index` | Zero-based position of the selected option |
| `probabilities` | Adjusted probabilities in input order |
| `confidence` | Probability of the selected option, equal to `probabilities[index]` |
| `calibrated` | Whether a temperature was applied |
| `confidence_status` | `experimental` when calibrated, otherwise `unavailable` |

Each question type has a separate temperature in `decision_calibration.openvino_i8`. If no coefficient is available, the answer is still returned and both probability fields are `null`. Invalid coefficients are rejected. On the INT8 CPU run, mean confidence was 53.22% for 1,171 ARC-TR questions, with 41.76% accuracy. On the 394 TurkReason law questions, mean confidence was 66.44% and accuracy was 78.43%. Confidence can run high or low depending on the task.

For the first question, 0 refers to the coast, 1 to the forest and 2 to the summit. If you reorder the options, the indices follow the new order.

### Input limits and weight formats

The passage, questions, options and markers are read in full. Requests exceeding 1,536 tokens are rejected. No character limit is applied to options. The `--trace` diagnostic includes token IDs that can reveal the text and should be kept private.

### Benchmarks

| Model | [TurkReason](https://huggingface.co/datasets/umutcaned/turkreason/tree/4cf301add0e867657446afc73d0da3820898ed15) (5,107) | [ARC-TR Challenge](https://huggingface.co/datasets/malhajar/arc-tr/tree/7e699ee056fc61934e50e3ede8ef0c84ef60036e/ARC-Challenge) (1,171) | [HakemBench](https://huggingface.co/datasets/ufakai/HakemBench) (4,275) |
| --- | ---: | ---: | ---: |
| **ARIF Decision 1** | **60.94%** | **41.50%** | **52.56%** |
| [Jev 1.13](https://docs.typesafe.ai/models) | 87.86% | 93.68% | 86.11% |
| [Microsoft Decision 1.1](https://openrouter.ai/microsoft/microsoft-decision-1.1) | 90.07% | 93.77% | 85.38% |
| [Karpo Decision 0.8B](https://huggingface.co/MachinePulseAI/karpo-decision-0.8B) | 62.01% | 41.67% | 60.70% |
| [Karpo Decision 2B](https://huggingface.co/MachinePulseAI/karpo-decision-2B) | 71.71% | 63.11% | 65.82% |
| [Karpo Decision 4B](https://huggingface.co/MachinePulseAI/karpo-decision-4B) | 81.79% | 84.63% | 78.43% |
| [UfakZeka Karar](https://ufakzeka.com/en/ufakzeka-karar) | 29.94% | 21.69% | 71.25% |
| [BTX24 Bilge 1B](https://huggingface.co/BTX24/BTX24-Bilge-Embedding-1B-Decision-MLP-INT4-G32) | 44.63% | 30.32% | 46.01% |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 66.71% | 74.89% | 76.58% |
| [Bilge 9B Base FP8](https://huggingface.co/DeepZeka/DeepZeka-Bilge-9B-Base-Fused-FP8) | 66.85% | 65.76% | 50.85% |

Each column shows accuracy over the full test set. ARIF answered 3,112, 486 and 2,247 questions correctly, respectively. On HakemBench, questions about the same passage were grouped into 2,346 requests. Ordinal scores had to match exactly.

HakemBench results for Jev, UfakZeka Karar and Qwen were calculated from [published predictions](https://github.com/ufakai/ufakzeka-karar/tree/a5b9ff2464a39bdda02e13d22db2c09adce59100/results/step9/runs). Some results were seen during development.

The accuracy tables report the original NVIDIA L4 measurements in BF16. The latency figures below were measured with version 1.0.0.

### CPU latency

On a 2.20 GHz Intel Xeon with six threads, the OpenVINO 2026.5.1 INT8 model took **380.4 ms** at the median and **700.1 ms** at the 95th percentile. The same 48 requests (66 to 337 tokens) were timed individually after four warm-up calls. Model loading and tokenization were excluded. The INT8 and FP32 builds selected the same answers on all 48 requests.

With the Rust engine kept in memory, median latency was **376.1 ms** on six threads and **375.0 ms** on twelve. This separate run included input parsing and tokenization.


---

## Türkçe

ARIF Decision Engine, [ARIF Decision 1](https://huggingface.co/mfurkanakinci/ARIF-Decision-1) modelini yerel işlemcide çalıştıran Rust motorudur. Aynı Türkçe metin hakkında birden çok soru tek bir JSON isteğinde gönderilebilir. Sorular tek geçişte puanlanır.

Modelin tamamı tek bir OpenVINO grafiğinde çalışır. Çıkarım için Python kurulumu, ayrı bir adaptör veya uzak bir hizmet gerekmez.

**1.0.1 sürümünde** çoktan seçmeli, ikili ve dereceli sorulara deneysel bir güven değeri (`confidence`) eklendi. Model ağırlıkları aynı kaldı. Cevap kalibrasyondan önce seçildiği için aynı puanlarla aynı seçenek işaretlenir. Motorla birlikte [aynı sürümün ayar dosyası](https://huggingface.co/mfurkanakinci/ARIF-Decision-1/blob/v1.0.1/config.json) kullanılır.

### Küçük karar modelleri

[Küçük modeller tablosunda](#small-decision-models) en fazla 1,3 milyar parametreli beş model karşılaştırıldı. İlk üç sütun testlerin tamamındaki doğru yanıt oranlarını gösterir. Son iki sütunda genel puanlara da dahil olan hukuk sorularının sonuçları verildi. TurkReason’da 394, HakemBench’te 308 hukuk sorusu var.

Kev’e sorular Türkçe verildi. Laya’nın seçenek başına 48 parçalık sınırı korundu. BTX24 için ikili ve dereceli sorular çoktan seçmeli biçimde sunuldu.

### Örnek istek

Model kartındaki kurmaca parkur tanıtımı için üç farklı türde soru aynı istekte yer alır.

[İngilizce bölümdeki JSON örneğinde](#example-request) girdi Türkçe verilmiştir.

`state` bütün soruların ortak metnidir. Her soru `instructions` alanına yazılır. `option_descs` ile seçeneklere aynı sırada açıklama eklenebilir.

| Tür | Seçenekler |
| --- | --- |
| `choice` | En az iki seçenek verilir. Tür belirtilmediğinde bu biçim kullanılır. |
| `noul` | Önce Hayır, sonra Evet gelir. `options` alanı atlanabilir. |
| `score` | 2 ile 16 arasında düzey en düşükten en yükseğe sıralanır. |

### Komut satırından kullanım

Linux x86-64 üzerinde güncel kararlı Rust, Cargo, C++17 derleyicisi ve Python 3 ile [derleme ve indirme komutları](#command-line) depo kökünde çalıştırılır. OpenVINO başlıkları ve kitaplıkları Python paketinden alınır. Motor çalışırken `LD_LIBRARY_PATH` ayarı korunur. 1.0.0 ağırlıkları varsa yeni motorla birlikte model klasöründe yalnızca `config.json` dosyasının yenilenmesi yeterlidir.

```bash
target/release/bilge-decision decide --model model --threads 6 --input examples/istek.json
```

Art arda gelen isteklerde `stream` ile model bir kez açılır. Her satırdan bir JSON nesnesi okunur. Boş olmayan her satır için bir sonuç ya da hata döner.

```bash
target/release/bilge-decision stream --model model --threads 6 < examples/istekler.jsonl
```

### Sonuç alanları

`answers` dizisindeki kayıtlar sorularla aynı sıradadır.

| Alan | Anlamı |
| --- | --- |
| `question_type` | Sorunun türü |
| `answer` | En yüksek puanı alan seçeneğin metni |
| `index` | Bu seçeneğin sıfırdan başlayan sıra numarası |
| `probabilities` | Seçeneklerin giriş sırasındaki düzeltilmiş olasılıkları |
| `confidence` | Seçilen cevabın olasılığı, `probabilities[index]` |
| `calibrated` | Sıcaklık katsayısının uygulanıp uygulanmadığı |
| `confidence_status` | Düzeltme uygulandıysa `experimental`, diğer durumda `unavailable` |

Her soru türü için `decision_calibration.openvino_i8` bölümünden ayrı bir katsayı okunur. Katsayı yoksa cevap yine verilir, olasılıklar ve güven değeri boş (`null`) kalır. Geçersiz katsayılar reddedilir. INT8 ile işlemcide yanıtlanan 1.171 ARC-TR sorusunda ortalama güven %53,22, doğru yanıt oranı %41,76 oldu. TurkReason’daki 394 hukuk sorusunda ise ortalama güven %66,44, doğru yanıt oranı %78,43 oldu. Güven değeri göreve göre isabetin üstünde veya altında kalabilir.

İlk soruda 0 kıyı, 1 orman, 2 zirve parkurunu gösterir. Seçeneklerin sırası değiştiğinde sıra numarasının anlamı da değişir.

### Girdi ve ağırlık biçimleri

Metin, sorular, seçenekler ve işaretler bir arada eksiksiz okunur. Toplam 1.536 parçayı geçen istek reddedilir. Seçeneklere karakter sınırı uygulanmaz. Tanılama için kullanılan `--trace` çıktısındaki parça numaralarından metin yeniden kurulabileceği için bu çıktı gizli tutulmalıdır.

### Test sonuçları

[Karşılaştırma tablosunda](#benchmarks) her testte doğru yanıtlanan soruların oranı gösterilir. ARIF ile TurkReason’da 5.107 sorunun 3.112’si, ARC-TR’de 1.171 sorunun 486’sı, HakemBench’te 4.275 sorunun 2.247’si doğru yanıtlandı. HakemBench’te aynı metne bağlı sorular 2.346 istekte birleştirildi. Dereceli sorularda tam eşleşme arandı.

Jev, UfakZeka Karar ve Qwen için HakemBench sonuçları [yayımlanan yanıtlardan](https://github.com/ufakai/ufakzeka-karar/tree/a5b9ff2464a39bdda02e13d22db2c09adce59100/results/step9/runs) hesaplandı. Bazı sonuçlar geliştirme sırasında görüldü.

Doğruluk tablolarında NVIDIA L4 üzerinde BF16 ile alınan ilk sonuçlar yer alır. Aşağıdaki işlemci süreleri 1.0.0 sürümünde ölçüldü.

### İşlemci süresi

2,20 GHz Intel Xeon işlemcide altı iş parçacığıyla OpenVINO 2026.5.1 INT8 sürümünün ortanca süresi **380,4 ms**, 95. yüzdelik süresi **700,1 ms** oldu. Dört ısınma isteğinden sonra 66 ile 337 parça uzunluğundaki 48 istek tek tek ölçüldü. Model yükleme ve metni parçalara ayırma süreleri dışarıda tutuldu. INT8 ve FP32 sürümlerinde 48 isteğin tamamında aynı yanıtlar seçildi.

Rust motoru bellekte tutularak yapılan ayrı ölçümde isteğin okunması ve metnin parçalara ayrılması da süreye katıldı. Ortanca süre altı iş parçacığıyla **376,1 ms**, on iki iş parçacığıyla **375,0 ms** oldu.
