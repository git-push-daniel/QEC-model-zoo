# Simulation-based pretraining for the LSTM decoder (QEC Model Zoo)

**Summary.** I added `lstm_sim` to the QEC Model Zoo: the zoo's own LSTM full decoder, first pretrained on ~15M simulated shots generated with Stim from Google's published noisy circuits, then fine-tuned on the real training shots. On **Google surface d5**, where real training data is scarce, accuracy rises from **62.5% (zoo LSTM) to 69.5%**, close to the MWPM baseline (70.8%). On **Google surface d3**, which has four times more real data, it matches the zoo LSTM (75.1%), which already beat MWPM there. Inference is unchanged, just a pretraining step on simualated data is added.

---

## 1. Motivation

My starting point was to explore how **simulators can be used for inference**: treat the simulator as a generative model of the experiment and infer the logical flip of each shot with sampling methods such as particle filtering over the rounds and MCMC for finding simulator parameters. I had experience with probabilistic-inference before so that was a natural first idea. That route ran into several practical problems:

- **Tooling.** My previous work used Julia with Gen.jl, and there was no practical interface from that stack to the QEC simulators and the zoo's Python codebase. I remember the existing frameworks for python were quite limited (this might be outdated information though) and I would have prefered to work with something I am familiar and comfortable with but making it work in here would have taken more time than I had available.
- **Complex simulators.** QEC simulators model noisy quantum circuits. Making sampling-based inference work on them requires turning a circuit into a tractable probabilistic model (which errors can occur, which alarms they trigger, how likely they are) and designing good proposals. That needs more background in quantum error correction than I had.
- **Missing structure for most datasets.** That probabilistic model (a circuit plus a noise model) is only published for the Google datasets. The DiCarlo, Lukin and Vandersypen datasets come as measurement records only, so a simulator would first have to be built by hand for each (Google also uses Stim which would have required me to do some reverse engineering here).

The Google datasets did, however, ship **Stim circuits with a calibrated noise model** (`circuit_noisy.stim`) for every experiment. This did not solve the problems above: in particular, Stim gives no simple way to obtain the probability of the logical flip for an individual shot, which is what sampling-based inference would need. But it does give a way to **generate realistic training data**, even though I understand this is not a perfect model of the real world it was enough for my goals here.

At the same time, some datasets have little real training data. **Google surface d5** has only 468k training shots spread over 13 experiments, and the zoo's LSTM reaches just 62.5% on it, far below MWPM (70.8%).

That led to the question of this report: **can simulated data be integrated into the LSTM's training to improve its performance?** I chose the LSTM because it reads the **raw per-round alarm sequences directly**. Most other zoo models depend on engineered features, and I lacked the domain background to design good ones. The feature-engineering code is also not part of the repository (hope I didn't just miss it), so it couldn't be applied to simulated shots.

## 2. Methodology

The approach reuses the existing LSTM rather than building a new model:

1. **Same model.** `lstm_sim` inherits from the zoo's `LSTMSequenceClassifier`: identical network (2-layer LSTM, hidden size 64), data loading, training step, checkpointing and inference.
2. **Pretraining on simulated data.** About 15M fresh simulated shots from the dataset's own Google circuits, generated in chunks of 260k. Each chunk is used once and discarded, so the model never sees a simulated shot twice. The real validation split picks the best pretraining point.
3. **Fine-tuning on real data.** The unchanged LSTM training on the real training shots, starting from the pretrained weights.

It plugs into the benchmark like any other zoo model: its own config (`lstm_sim.yaml`) and train/inference experiment configs for d3, d5 (and d25 is possible but I never run the experiments on that). The zoo's runners, data loader and evaluation are unchanged.

The configuration differs from the zoo LSTM in the added pretraining stage, batch size 512 (vs 64, for efficiency with millions of shots when running on my macbook), learning rate 2e-3 (vs 1e-3, to compensate for the larger batch), and 20 fine-tuning epochs at 0.3× the learning rate. I meant to keep the config as similar to the reported lstm model but I needed to make some adjustments for my environment.

## 3. Data format: key observations

- **Shots are sequences of alarms.** An alarm ("detector") fires when a parity check changes between rounds; the label is whether the logical value flipped compared with an error-free run.
- **Raw format.** The zoo stores each shot as a grid with one row per round (`num_rounds` = rounds + 1) and 8 (d3) or 24 (d5, d25) columns. In the surface codes, the **first and last rows are only half-filled** (−1 elsewhere), because only one type of check gives a usable alarm at the start and at the final readout (from what I understand). Every zoo shot records its original Google experiment folder (`stim_file`) and its index in that folder's files (`source_shot_id`). That makes the zoo's raw data checkable against Google's originals. The tests in `QEC_model_zoo/tests/test_stim_shot_generator.py` check this for our utilities and simulator (see next section for simulator):
  1. For the first 5 training shots of every experiment, read Google's original alarms (`detection_events.b8`), convert them with the same function the simulator uses (`to_raw_rows`), and compare them cell by cell with the zoo's `raw.parquet`.
  2. Compare every training label with Google's ground truth (`obs_flips_actual.01`).
  3. Check that simulated shots have the dataset's row lengths, column count and −1 padding pattern.

## 4. Simulator design (`StimShotGenerator`)

- **Google's own noisy circuits.** Each experiment's `circuit_noisy.stim`, so simulated alarms have the same qubits, order and per-qubit, per-gate noise as the real ones (as much as the simulator can model). Having this is what enables sampling honestly.
- **Experiments discovered from the training split**, via the `stim_file` column (the same convention as the zoo's MWPM baseline). Equal shots per experiment, matching the real data's balance. The layout (half-filled or full rows) is chosen automatically and checked against the dataset.
- **No data storing.** Samplers are compiled once and given a random seeded; each call returns new shots and nothing is written to disk. The results should be reproducible with the same seed even though the data is not saved. I decided to do it like this simply because I was already dealing with too much data saving/loading.

## 5. Results

Test sets: the zoo's own splits (d5: 130k shots, d3: 520k shots). Higher accuracy and lower logical error rate (LER) per round are better.

| Model | d5 accuracy | d5 LER/round | d3 accuracy | d3 LER/round |
|---|---|---|---|---|
| LSTM (zoo, published) | 62.5% | 0.060 | 75.1% | 0.028 |
| `lstm_sim`, simulated data only (only pretraining)* | 66.6% | 0.047 | – | – |
| **`lstm_sim`, pretraining + fine-tuning** | **69.5%** | **0.039** | **75.1%** | **0.028** |
| MWPM (zoo baseline) | 70.8% | 0.036 | 71.6% | 0.034 |
| Reference: Google tensor-network decoder** | *76.4%* | – | *75.4%* | – |

First run, learning rate 1e-3, no fine-tuning *
Shipped with Google's data. Approximately the best possible model-based decoder - a reference point rather than a benchmark entry.

**d5: large gain, not yet at the baseline.**
- Pretraining alone lifts the LSTM by 4.1 points.
- With fine-tuning (and the higher learning rate) it gains 7.0 points in total and gets within 1.3 points of MWPM.
- Per round count, it is within about 0.5–2.2 points of MWPM throughout, and slightly ahead on the longest experiments (per-round table printed by `QEC_model_zoo/analysis/compare_lstm_sim.py --dataset googled5`, computed from the predictions in `experiments/predictions/inference_full_decoders_lstm_sim_googled5/lstm_sim.json`).
- The step from 66.6% to 69.5% combined changes in two places (learning rate and addition fine-tuning), so their contributions can't be separated cleanly (this was not the best approach to experiment design unfortunately).

**d3: no change.**
- `lstm_sim` matches the zoo LSTM (75.06% vs 75.07%). Both clearly beat MWPM and are within about 0.4 points of the tensor-network reference.
- d3 has 2.08M real training shots, four times as many as d5, and the LSTM already sits close to the best achievable accuracy, so there was little for simulated data to add.
- d5 is also the harder task (larger code, more checks per round, a longer error history to track), which is where extra data pays off.

**Inference speed.** The $\mu s$/shot numbers cannot be compared - the published results were timed on a NVIDIA GPU, mine on an macbook (running on MPS not Cuda, different specs, etc.). Only training changed though: the network and inference code are identical, so `lstm_sim`'s inference speed should be considered the same as the original LSTM's.

## 6. Discussion

My main take is that **simulators are very effective at supplying data**. The simulated noise is a simplification. It is still realistic enough for the network to learn the main structure of the decoding problem from millions of examples. Fine-tuning on real data then adapts the model to what the simulator misses. The pretrain-then-fine-tune pattern turns a data-starved model (trained on d5) into one competitive with the baseline, at no cost at inference time. Where real data is already plentiful (d3), the benefit disappears, so simulation is most useful precisely where real data is expensive, and in the presence of a reliable simulator, the pretrain-then-fine-tune approach could be really promising for other datasets and models too.

## 7. Further work and recommendations

- **Simulator-based inference.** Unfortunately I did not get to try sampling-based inference with the simulator itself (particle filtering, DE-MCMC over noise parameters). It would be worth exploring, especially because it yields a **probability for each prediction**, i.e. confidence estimates rather than only hard labels (both for final predictions and for noise params). This could be very useful for evaluating the reliability of our models.
- **Calibration.** It would also be interesting to check how well calibrated the models are: whether a predicted probability of, say, 0.8 for a logical flip really corresponds to a flip in about 80% of such shots, or whether the models are overconfident. This matters for decoders, since a well-calibrated confidence tells you which predictions to trust. It would also show whether pretraining on simulated data changes the LSTM's calibration, not just its accuracy. I did not do this now because the benchmark only stores hard 0/1 predictions, so every model would have had to be rerun to obtain its predicted probabilities and classical decoders such as MWPM do not output probabilities at all (when I thought about it my result where already run and running all model would have taken too long). I really think this is a good direction for a better evaluation of models overall.
- **Same pipeline for other zoo models.** Not tested. I am especially curious about **TabPFN**: fitting a **LoRA adapter on simulated data from several datasets at once, or just fine tuning it without PEFT even**, then using that single adapted model on all of them, seems very promising and quite fitting for that model class. I considered it out of scope because doing it properly takes considerable time, and because it needs the zoo's feature engineering reimplemented for simulated shots.
- **Cheaper improvements to `lstm_sim`:**
  - proper fine tuning on the model hyper parameters and the **ratio of synthetic data**
  - a clean ablation that changes one setting at a time

## 8. Limitations

- **Time.** I could only spend a few hours on this, most of it on understanding the codebase, the data formats and the QEC background. With more background on the task, more could realistically have been done.
- **Narrow evaluation.**
  - Single runs (one seed), no hyperparameter search.
  - Results only for Google surface d3 and d5; d25 is supported but not yet run.
  - The non-Google datasets have no simulator.

---

## Appendix: implementation and reproduction

**Added to the repository:**

| File | Purpose |
|---|---|
| `QEC_model_zoo/data/stim_shot_generator.py` | simulator: Google circuits -> shots in the zoo raw format |
| `QEC_model_zoo/model/full_decoder/sequence/lstm_sim_sequence_classifier.py` | `lstm_sim`: LSTM + simulated pretraining + fine-tuning |
| `experiments/configs/model/full-decoder/lstm_sim.yaml` | model settings |
| `QEC_model_zoo/model/full_decoder/model_cards/lstm_sim.yaml` | model card |
| `QEC_model_zoo/benchmark/*/full_decoder/configs/{train,inference}/*_lstm_sim_googled{3,5,25}.yaml` | experiment configs |
| `QEC_model_zoo/analysis/compare_lstm_sim.py` | comparison with the zoo LSTM, MWPM and Google's reference decoders |

**Modified:**
- `classifier_factory.py`: registers `lstm_sim`.
- `lstm_sequence_classifier.py` and `eval_full_decoder_experiment.py`: Apple MPS support; CUDA behaviour unchanged.
