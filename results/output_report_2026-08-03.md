# Russian / Low-Resource Keyword Spotting (KWS): Research Trajectory, Technical Trade-offs, and Doctoral Opportunities

## 1. Scope and Main Takeaways

Keyword spotting (KWS) is the task of detecting a target word, phrase, or user-defined trigger inside continuous speech. In practice, KWS spans wake-word detection, command spotting, query-by-example spoken term detection, and open-vocabulary keyword retrieval. For Russian and other low-resource languages, the central challenge is not only recognizing the keyword, but doing so with low false-accept rate, low latency, small memory footprint, and robust performance under speaker variation, accent/dialect shift, noise, reverberation, and device mismatch. This is why the field has evolved from classical alignment-based systems into compact deep models, end-to-end streaming architectures, and self-supervised transfer learning.

The research evidence points to two broad methodological families. The first is the traditional route: DTW/template matching, HMM/GMM-HMM, keyword-filler decoding, and hand-engineered feature pipelines built on MFCCs or log-Mel features. The second is the deep-learning route: CNN/RNN/CRNN/Transformer backbones, CTC- and RNN-T-based streaming models, attention-based or embedding-based matching, candidate generation plus verifier/re-ranking, and SSL-based transfer learning. Classical methods remain competitive in settings where interpretability, fixed vocabularies, and engineering simplicity dominate. Deep methods dominate when data efficiency, robustness, or open-vocabulary flexibility are needed.

For Russian specifically, the most important conclusion is that publicly visible evidence remains fragmented. There is a commercial Russian wake-word dataset page with useful metadata but no fully public benchmark protocol [1]. There is also a strong multilingual benchmark-style corpus that explicitly includes Russian and Ukrainian, with forced alignments and train/validation/test splits [2]. However, the search did not uncover a public, Russian-specific, standardized streaming benchmark comparable to the major English wake-word benchmarks. That gap is itself a strong doctoral opportunity.

## 2. Research Trajectory: From Classical Spotting to Deep Streaming KWS

### 2.1 Traditional KWS: Explicit Alignment, Template Matching, and Grammar-Based Decoding

Traditional KWS starts from the assumption that keyword detection can be reduced to alignment or similarity search in a feature space. A query word is represented by a template, a phonetic lattice, or a state model; incoming audio is then compared via DTW distance, HMM likelihood, or a keyword-filler decoding procedure. This family includes early spoken term detection and industrial keyword spotting systems that often integrate language knowledge, pronunciation variants, and rule-based post-processing. A Russian keyword spotting system reported in the literature used large-vocabulary continuous speech recognition plus Russian morphological processing and achieved practical gains by combining baseline statistical methods with linguistic rules [3].

This route is attractive because its assumptions are transparent: keywords have relatively stable temporal patterns, background speech can be modeled as filler, and lexical knowledge can prune the search space. The downside is equally clear. These systems typically need dictionaries, alignments, or hand-crafted grammar components; they are brittle under domain shift; and they do not naturally solve open-vocabulary or highly personalized spotting. In low-resource Russian conditions, the reliance on lexicons and accurate pronunciation variants can become a bottleneck rather than an advantage.

### 2.2 Deep KWS: Learning Representations, Search, and Decision Rules

Deep learning changed KWS by making the feature extractor and much of the decision logic learnable. CNNs became the default compact backbone because they are efficient, quantizable, and easy to deploy on-device. RNNs and GRUs added temporal memory. Transformers then introduced stronger long-range context modeling, and the Keyword Transformer showed that a pure self-attention model can match or surpass prior SOTA on Speech Commands while remaining conceptually simple [4].

More importantly, end-to-end streaming KWS emerged. CTC-based systems learn frame-level alignments without requiring exact keyword boundaries. RNN-T variants jointly learn acoustic and language-like components and support arbitrary keyword phrases without OOV limitation. The Google streaming KWS work used RNN-T biasing to steer the model toward a target keyword [5]. Amazon’s wake-word work showed that latency and false accepts can be explicitly optimized by modifying training loss, rather than being left entirely to post-processing [6]. More recent end-to-end open-vocabulary systems use W-CTC forced alignment plus a verifier [7], or CTC-aligned audio-text embeddings that dynamically align audio with target text during streaming inference [8].

The practical implication is that deep KWS does not eliminate decoding; it changes where search happens. Classical systems search explicitly over templates or HMM states, while modern systems often learn an implicit alignment and then apply a lightweight verifier or calibrated threshold. In both cases, the final user experience depends on the decision layer, not only on the encoder.

## 3. Technical Comparison Across Core Dimensions

### 3.1 Summary Table

| Dimension | Traditional Route | Deep Learning Route | Key Trade-off / Best Fit |
|---|---|---|---|
| Feature representation | MFCC, PLP, log-Mel, template trajectories | Learned embeddings, SSL features, multi-view representations | Traditional features are stable and cheap; learned features are more transferable |
| Acoustic modeling | DTW, HMM, GMM-HMM, keyword-filler | CNN, RNN, Transformer, CTC, RNN-T | Classical models are explicit; deep models capture richer variation |
| Language modeling | Lexicon, pronunciation variants, grammar | Implicit in CTC/RNN-T/attention, or external verifier/LM | Grammar-based systems are controllable; deep systems support open vocabulary |
| Retrieval / decoding | Viterbi, DTW score, lattice search | Beam search, alignment path scoring, verifier reranking | Deep methods are more flexible but often still need candidate scoring |
| Post-processing | Thresholds, smoothing, cooldown, trigger suppression | Same, plus calibration and secondary verifier | Deployment quality often depends more on post-processing than on raw accuracy |
| Training supervision | Mostly fully supervised | Supervised, weakly supervised, self-supervised, transfer learning | Low-resource KWS strongly favors SSL and transfer |
| Streaming / online | Natural with sliding windows and HMM search | CTC/RNN-T/streaming Transformer with chunking | Classical streaming is simpler; deep streaming is more powerful but harder to engineer |
| Robustness | Often fragile under domain shift | Better with augmentation + SSL + multilingual pretraining | Deep models are usually more robust, but threshold tuning remains critical |
| Deployment footprint | Small and predictable | Small to large; often requires quantization/distillation | Classical systems are easier on-device; deep systems often win on accuracy |
| Best use case | Fixed vocabularies, high interpretability, low-resource engineering prototypes | Low-resource transfer, open-vocabulary, personalized, multilingual, noisy real-world deployment | Choice depends on the balance among data, latency, and engineering budget |

### 3.2 Feature Representation: Hand-Crafted vs Learned

Traditional KWS usually relies on MFCCs, filterbanks, or similar compact acoustic descriptors. These features are efficient and remain highly practical for on-device systems, especially where model size and CPU budget are strict constraints. Their weakness is that they encode a relatively fixed notion of local spectral structure, so they do not adapt strongly to language, speaker, or noise idiosyncrasies.

Deep KWS commonly begins with the same acoustic front-end but learns a better latent representation downstream. The current trend is to use SSL encoders or pretrained speech foundation models as feature extractors, then fine-tune them for spotting. This is especially important in low-resource settings. Work on few-shot KWS and mixed-speech spotting shows that large-scale SSL pretraining, particularly HuBERT, combined with mix-training, yields strong performance under both clean and mixed conditions [9]. Similarly, quantized foundation-model-based user-defined KWS demonstrates that pretrained audio-text representations can be adapted to resource-constrained settings while preserving competitive performance [10].

For Russian, this means the feature question is not simply “MFCC or not.” A more useful framing is: how much language-specific signal is needed after SSL pretraining, and how much can be delegated to transfer learning? In a low-resource Russian pipeline, the best answer is often a hybrid: compact acoustic features for the first stage, and SSL or pretrained representations for the main detector or verifier.

### 3.3 Acoustic and Language Modeling

Traditional HMM-based systems separate acoustic modeling from lexical modeling. Keyword-filler systems often use a lexicon and pronunciation rules to constrain the search. This is powerful when the vocabulary is fixed and the spelling-to-pronunciation mapping is reliable. It becomes harder when the task is open-vocabulary, phrase-level, or user-defined keyword spotting.

Modern deep systems blur this separation. In CTC, the model learns framewise posteriors over labels plus blanks; in RNN-T, the prediction network contributes a language-like conditioning effect; in attention-based systems, the sequence-level context is learned directly. This makes open-vocabulary spotting feasible. The streaming open-vocabulary work using W-CTC and verifier explicitly trains on full-script data and avoids forced alignment pipelines such as Montreal Forced Aligner [7]. The CTC-aligned audio-text embedding work also effectively turns “language modeling” into audio-text matching [8].

For Russian, language modeling matters because the lexical surface form can vary substantially across inflectional forms. However, the evidence base found here does not justify overclaiming that Russian necessarily requires lemma-based or phoneme-based spotting in all cases. A more evidence-grounded statement is that Russian’s morphology makes task definition more important: surface-form spotting, lemma spotting, and phonetic spotting are different tasks, and each should be benchmarked separately if the goal is a robust scientific contribution [3]. That is a doctoral opportunity, not an established conclusion.

### 3.4 Retrieval, Decoding, and Verification

Traditional systems often use DTW, Viterbi, or lattice search over ASR output. A Russian system based on large vocabulary continuous speech recognition used lattice-based substring search together with morphological variants and reported practical improvements [3]. This style is still valuable in spoken term detection and low-resource settings, especially when the keyword list is not tiny.

Deep systems have expanded the menu of retrieval strategies. Three representative patterns stand out. First, candidate generation plus verifier: the model proposes a candidate occurrence or alignment, then a second module verifies the match. Second, dynamic alignment plus similarity scoring: CTC-aligned audio-text embeddings aggregate frame-level evidence on the fly [8]. Third, biasing or open-vocabulary decoding: RNN-T systems can be biased toward a user-specified keyword, supporting arbitrary phrases without OOV issues [5].

The main trade-off is between flexibility and control. Classical decoding is easier to reason about and can leverage strong lexical knowledge. Deep retrieval is more general but often requires careful calibration and runtime tuning. For Russian low-resource work, a candidate-generation-plus-verifier framework may be a particularly promising middle ground because it allows one to use a strong pretrained encoder while keeping the second-stage verification interpretable and adjustable.

### 3.5 Post-Processing, Thresholds, and Calibration

In practical KWS, the detector score is only the beginning. System behavior depends on threshold choice, smoothing, trigger suppression, cooldown windows, and calibration. The wake-word literature repeatedly shows that false accepts are more costly than misses in many assistant-style deployments, which is why EER is not always the most informative metric [11]. The Interspeech KWS tutorial emphasizes that ROC/DET, false alarms per hour, TWV, and PR curves are more meaningful in real wake-word settings than accuracy alone [11]. The KAIST user-defined KWS work also explicitly uses DET analysis to expose FAR/FRR trade-offs [12].

Latency-aware training is another key post-processing issue, because a model that fires too late is effectively wrong even if the final score is high. Amazon’s latency control work is important because it turns latency into a training objective: by shifting positive alignment earlier with probability b, the model can trade some accuracy for earlier detection and lower false accepts at a fixed latency target [6]. This is a particularly relevant idea for Russian on-device wake words, where small latency improvements can matter more than marginal gains in offline accuracy.

### 3.6 Training Paradigms: Supervised, Weakly Supervised, Self-Supervised, and Transfer Learning

Supervised learning remains the default for most KWS systems, especially compact keyword classifiers. Yet in low-resource settings, the amount of labeled keyword data is often too small to train a robust detector from scratch.

Weak supervision and semi-supervision address this gap by mining untranscribed speech or using ASR pseudo-labels. Amazon’s wake-word work demonstrates that large untranscribed corpora can be mined with an ASR plus lexicon filtering pipeline to obtain useful wake-word training examples [6]. This is valuable because it reduces annotation cost while still supporting task-specific fine-tuning.

Self-supervised pretraining is now arguably the most important tool for low-resource KWS. Few-shot KWS from mixed speech shows that SSL pretraining and mix-training together produce strong and stable results [9]. Quantized foundation-model-based user-defined KWS also shows that pretrained speech models can be adapted to resource-constrained keyword matching tasks [10]. For Russian, SSL is particularly attractive because it can exploit unlabeled local speech, cross-lingual corpora, and multilingual resources such as MSWC [2].

Transfer learning is especially important because Russian-specific labeled data are limited, whereas multilingual or English-rich resources are abundant. The practical conclusion is that a Russian KWS thesis should almost certainly include transfer as a core method rather than as an optional add-on.

## 4. Russian and Slavic Evidence: What Exists, What Is Missing, and What It Means

### 4.1 Direct Russian Evidence

The most direct publicly visible Russian wake-word resource found here is a commercial dataset page titled “Russian Wake Words & Voice Commands Speech Data” [1]. It reports 20,000+ recordings, 50+ participants, 16 kHz single-channel audio, silent and noisy conditions, and native Russian speakers from Russia. It is useful evidence that Russian wake-word data can be collected at scale and that the problem is commercially relevant.

The key limitation is that this resource does not expose a fully public benchmark protocol, fixed splits, or a public leaderboard. That means it is useful as a data source, but weak as an academic benchmark. For doctoral work, that distinction matters. A commercial dataset can support experiments, but a reproducible thesis generally needs a more transparent protocol.

A second and more important source is MLCommons Multilingual Spoken Words Corpus [2]. It explicitly includes Russian, Ukrainian, and many other languages, with more than 340,000 keywords and 23.4 million 1-second spoken examples. It also provides forced alignments and train/validation/test partitions. This is a genuine benchmark-style resource and likely the most useful public asset for Russian low-resource KWS.

A third Russian-relevant piece of evidence is a Russian spoken term detection system paper that used large-vocabulary continuous speech recognition, Russian morphological processing, and lattice-based keyword spotting [3]. It is not a public benchmark, but it shows that Russian KWS/STD has been explored in classical pipeline form and that morphological variation and linguistic knowledge were used explicitly. That suggests a viable line of research but also confirms the lack of an obvious standardized Russian benchmark.

### 4.2 What Is Missing

The search did not identify a widely recognized Russian-only public benchmark with standardized streaming evaluation, public leaderboards, and reproducible operating points comparable to the English wake-word ecosystem. That absence is meaningful. It suggests that Russian KWS is under-infrastructured rather than over-solved.

The evidence also shows that streaming evaluation is often absent from Russian-specific resources. The Russian commercial dataset page does not publish a streaming protocol [1]. The Russian spoken term detection system paper reports MTWV and RTF, but the abstract evidence does not establish a standardized online benchmark [3]. In contrast, non-Russian wake-word work often explicitly discusses FRR/FAR, DET, and latency [11][12].

### 4.3 What This Means for Research Design

For Russian KWS, the methodological implication is that the research question should not be framed as “Which model is best on Russian?” but rather as “How can Russian KWS be made reproducible, low-variance, and deployable under a benchmark protocol that captures real operating constraints?” That framing opens room for contributions in dataset design, evaluation protocol design, calibration, and streaming inference, not only in network architecture.

## 5. Evidence-Mapped Comparison of Major Method Families

### 5.1 Fixed-Vocabulary Wake Word Spotting

Fixed-vocabulary wake word spotting is the most mature and operationally common KWS scenario. It includes “Alexa”-style triggers, command words, and small closed sets. Traditional CNNs, DS-CNN variants, and small-footprint RNNs are still very relevant here, because they are efficient and easy to quantize. When the vocabulary is fixed and the deployment hardware is constrained, a compact discriminative classifier with good post-processing can be hard to beat.

Yet the evidence suggests that fixed-vocabulary systems are no longer the main frontier. The frontier is now in robust training, latency control, and false-accept calibration. Amazon’s latency-control work shows that accuracy and latency should be optimized jointly [6]. The open-source openWakeWord ecosystem similarly emphasizes streaming scores, false-reject/false-accept control, and on-device inference [13]. For Russian, a fixed-vocabulary wake-word thesis would need to make a strong claim about robustness or calibration rather than merely classification accuracy.

### 5.2 User-Defined / Query-by-Example KWS

User-defined KWS and QbE are increasingly central because they allow a user to specify a new keyword without retraining a full ASR system. The KAIST metric-learning work explicitly targets user-defined keyword detection and uses a unified evaluation protocol with DET analysis [12]. The streaming open-vocabulary W-CTC work [7] and the CTC-aligned audio-text embedding work [8] show that the field has moved toward fully end-to-end streaming solutions that can detect arbitrary phrases.

This route is especially appealing for Russian because it reduces dependence on a closed, precompiled vocabulary. If a language has morphological richness and many practical keyword variations, query-by-example and user-defined spotting can absorb variation better than a strictly closed-set classifier. However, that advantage only materializes if the query representation is strong and the verifier or scorer is calibrated.

### 5.3 Open-Vocabulary Streaming KWS

Open-vocabulary streaming KWS is the most technically ambitious route. It aims to accept arbitrary words or phrases, process audio online, and return detections with low latency. The W-CTC pipeline [7] avoids forced alignment bottlenecks and uses an end-to-end fully streaming framework. The CTC-aligned audio-text embedding method [8] dynamically aligns the audio and text on the fly and achieves competitive performance with only 155K parameters.

This is a strong doctoral direction because it combines algorithmic novelty with practical relevance. For Russian, the challenge is that the task will likely require multilingual or SSL-based priors, since pure Russian-only data are unlikely to be sufficient for a robust open-vocabulary system. That makes this route a strong fit for a thesis centered on low-resource transfer and streaming retrieval.

## 6. Performance–Complexity–Annotation Trade-offs

The main trade-off triangle in KWS is performance, complexity, and annotation demand. Traditional DTW or HMM systems have low annotation needs if a lexicon exists, but they often underperform under domain shift. Small CNNs are computationally efficient but usually need labeled keyword data. Transformers tend to improve recognition quality but can demand more data and more careful deployment engineering. End-to-end streaming models are powerful but usually require more sophisticated alignment, calibration, and memory management.

The evidence suggests a fairly stable pattern. If annotation is scarce, SSL pretraining plus fine-tuning is the most efficient route [9][10]. If deployment latency is severe, streaming architectures with explicit latency control are necessary [6][7][8]. If false alarms are costly, threshold calibration and verifier design become crucial [11][12][13]. If the device is tiny, quantization, distillation, or lightweight convolutional models remain indispensable [10][13].

For Russian, this triangle is even more constrained because the benchmark and data ecosystem is thinner. That means architectural novelty alone is unlikely to be enough. A publishable and durable thesis should explicitly optimize at least two of the three axes while grounding the work in a reproducible Russian or Russian-plus-multilingual benchmark.

## 7. Why Certain Directions Are Better Doctoral Bets

### 7.1 Low-Resource Russian Generalization and Robustness

This is the strongest long-term direction because it has a genuine evidence-backed gap. Russian-specific public KWS resources are limited and fragmented [1][2][3]. At the same time, the low-resource KWS literature shows that SSL and transfer are effective and increasingly essential [9][10]. A thesis can contribute by studying how multilingual or self-supervised models transfer to Russian under accent, noise, and device shift.

A strong version of this topic would not merely report accuracy gains. It would analyze which invariances transfer, how much target-language data are needed to close the gap, and whether phonetic or morphological variation should be modeled explicitly. That would turn an engineering problem into a scientific one.

### 7.2 Streaming False-Alarm Control and Calibration

This is another high-value direction because it directly affects real-world usability. The wake-word literature repeatedly shows that a system with high offline accuracy can still be poor in deployment if it fires too often or too late [6][11][12]. A Russian thesis on calibration could be very valuable if it develops operating-point-aware evaluation, threshold transfer across domains, or latency-aware calibration under noise and accent shift.

The evidence base is strong enough to justify this topic. Amazon’s latency-control paper [6] offers a concrete mechanism for trade-off learning. The tutorial and user-defined KWS sources emphasize DET/FAR/FRR-style evaluation rather than simple classification accuracy [11][12]. The gap is that these ideas have not yet been unified specifically for Russian KWS.

### 7.3 SSL + Few-Shot / User-Defined Russian Keywords

This is arguably the most practical and publishable route. The literature shows that few-shot KWS from mixed speech becomes much stronger with SSL and mix-training [9]. Open-vocabulary and user-defined spotting also provide a natural setting for Russian, especially if a local application needs custom words, names, or phrases.

A dissertation here could focus on a reusable pipeline: multilingual SSL encoder, query encoder, streaming scorer, and calibrated verifier. The novelty would lie not only in model design, but also in evaluating how well the system adapts to Russian-specific phonetic and morphological variation.

### 7.4 KWS–ASR Joint Modeling

This direction is attractive because it unifies related tasks and may reduce data hunger. CTC, RNN-T, and audio-text matching methods all implicitly show that KWS and ASR share intermediate representations [5][7][8]. A joint model could support keyword triggering, phrase recognition, and limited ASR with shared encoders.

For Russian, joint modeling is especially appealing if the target use case includes commands, phrases, and wake words under a shared interface. The risk is complexity: joint systems can become hard to benchmark cleanly unless the evaluation protocol is carefully designed.

### 7.5 Benchmark and Protocol Construction

This is the most infrastructure-heavy direction, but also one of the most durable. A clear public benchmark for Russian KWS would solve a real gap and create a long-term research platform. The evidence suggests this is currently missing or incomplete [1][2][3]. A thesis could define fixed splits, operating points, FAR/FRR/latency metrics, and standard noise/device subsets, then release baselines and protocols.

This direction is attractive if the goal is a thesis with sustained impact. The downside is that dataset building can be time-consuming, but it also tends to yield publications and reuse value beyond a single model.

## 8. How to Argue That a Direction Is Worth Investing In

A convincing thesis argument should rely on at least four kinds of evidence.

First, a **data gap**: Russian-specific open benchmark resources are limited, while the available public assets are either multilingual [2] or commercial without a public protocol [1]. Second, a **method gap**: strong recent methods exist for streaming, open-vocabulary, few-shot, and SSL-based KWS [5][6][7][8][9][10], but they have not been systematically adapted to Russian. Third, a **metric gap**: KWS requires FAR/FRR/DET/latency operating-point evaluation, and accuracy alone is insufficient [11][12]. Fourth, a **deployment gap**: false-accept control and latency matter more than offline classification scores in real assistants [6][13].

A good dissertation proposal can therefore be structured around a simple claim: Russian KWS is not underexplored because the model classes are unavailable, but because the benchmark, calibration, and adaptation problems remain unsolved. That claim is better supported by the evidence than a vague statement about “low-resource difficulty.”

## 9. Recommended Thesis Prioritization

### Priority 1: Russian low-resource generalization under multilingual and SSL transfer
This should be the primary axis if the goal is a robust scientific contribution. It has strong method support, clear data gaps, and a direct path to benchmarkable results [2][9][10].

### Priority 2: Streaming false-alarm control and calibration
This should be the second axis because it is central to real wake-word usability and remains insufficiently unified in Russian-specific work [6][11][12][13].

### Priority 3: User-defined / query-by-example Russian KWS
This is especially attractive if the application requires custom triggers or names and if the goal is a practical but still scientific thesis [7][8][12].

### Priority 4: KWS–ASR joint modeling
This is promising but should likely be treated as a secondary expansion unless there is strong access to aligned speech data [5][7][8].

### Priority 5: Russian benchmark and protocol construction
This is the highest infrastructure value but also the highest setup cost. It is a very strong option if the aim is to build a reusable research platform [1][2][3].

## 10. Consolidated Roadmap for a Russian KWS Doctoral Project

A coherent doctoral project could proceed in five layers. The first layer defines the task carefully: fixed-word, user-defined, open-vocabulary, or QbE. The second layer builds a reproducible dataset and benchmark, ideally combining Russian data with MSWC Russian subsets [2] and any locally collected material. The third layer establishes a strong baseline, likely a compact CNN or streaming encoder plus a verifier. The fourth layer introduces SSL transfer, multilingual adaptation, or dynamic alignment. The fifth layer evaluates operating-point-aware performance: FAR, FRR, DET, latency, and robustness across noise, speaker, and device shift.

Such a project is durable because it does not depend on one model family. If a compact CNN wins, the contribution is still valid. If SSL transfer dominates, the thesis still has a clear scientific direction. If benchmark construction becomes the main output, that itself is a major contribution. The key is to tie every model choice to an explicit evidence-backed bottleneck.

## 11. Conclusion

The KWS field has evolved from classical DTW/HMM/template matching into a deep-learning ecosystem centered on compact CNNs, sequence models, Transformers, CTC/RNN-T, and SSL-based transfer. Traditional methods still matter when the vocabulary is fixed, data are scarce, and interpretability is required. Deep methods dominate when robustness, transferability, and streaming open-vocabulary detection matter most. For Russian, the current evidence suggests a genuine infrastructure gap rather than a lack of application relevance: there is a commercial Russian wake-word dataset, a strong multilingual corpus that includes Russian, and at least one Russian spoken-term detection system, but no clearly established public Russian streaming benchmark [1][2][3].

That gap creates a strong doctoral opportunity. The most defensible long-term research bets are low-resource Russian generalization, streaming calibration and false-alarm control, SSL-based user-defined keyword spotting, and benchmark/protocol construction. These directions are not only technically interesting; they are also the ones most likely to remain relevant after any single model architecture becomes obsolete.

## 参考文献

[1] [Russian Wake Words & Voice Commands Speech Data](https://www.futurebeeai.com/dataset/wake-words-and-commands-dataset/wake-words-and-commands-russian-russia)  
[2] [MLCommons Multilingual Spoken Words Corpus](https://mlcommons.org/datasets/multilingual-spoken-words)  
[3] [A Russian Keyword Spotting System Based on …](https://pdfs.semanticscholar.org/4f1a/b703a7b88af5fdb4748e765fb3e3709c8107.pdf)  
[4] [Keyword Transformer: A Self-Attention Model for Keyword Spotting](https://www.isca-archive.org/interspeech_2021/berg21_interspeech.pdf)  
[5] [Streaming Small-Footprint Keyword Spotting Using Sequence-to-Sequence Models](https://research.google/pubs/streaming-small-footprint-keyword-spotting-using-sequence-to-sequence-models)  
[6] [Latency Control for Keyword Spotting](https://assets.amazon.science/ae/c7/e61fdf8c4cc0bd7980ef42bfa38b/latency-control-for-keyword-spotting.pdf)  
[7] [Fully End-to-end Streaming Open-vocabulary Keyword Spotting](https://www.isca-archive.org/interspeech_2025/kim25d_interspeech.pdf)  
[8] [CTC-aligned Audio-Text Embedding for Streaming Open-vocabulary Keyword Spotting](https://arxiv.org/html/2406.07923v1)  
[9] [Few-Shot Keyword Spotting from Mixed Speech](https://www.isca-archive.org/interspeech_2024/yuan24b_interspeech.pdf)  
[10] [Quantization and Multi-Scale Linear Attention with Pretrained Foundation Models for User-defined Keyword Spotting](https://aclanthology.org/2024.icon-1.31.pdf)  
[11] [Deep Spoken Keyword Spotting (Interspeech 2022 tutorial)](https://ilopez.es/wp-content/uploads/2022/09/tutorialis22.pdf)  
[12] [Metric Learning for User-defined Keyword Spotting](https://mm.kaist.ac.kr/projects/kws)  
[13] [openWakeWord](https://github.com/dscripka/openWakeWord)