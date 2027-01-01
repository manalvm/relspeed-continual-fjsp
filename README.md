# Relative, Not Absolute: Peer-Relative Speed Encoding Against Catastrophic Forgetting

Material for the paper "Relative, Not Absolute: Peer-Relative Speed Encoding Against Catastrophic Forgetting in Continual Graph Reinforcement Learning for Flexible Job-Shop Scheduling".

| Folder | Contents |
|---|---|
| `2_experiments` | Code, Kaggle notebooks and result files of every experiment in the paper |
| `3_problems_and_data` | The scheduling problems: test sets, samples of the training problems with the program that generates all of them, and the 30 published instances |
| `4_raw_outputs_and_weights` | Raw outputs of the Kaggle notebooks, including the trained weights (about 1 GB). Not in this repository because of its size |

## Experiments

Table and figure numbers are those of the 12-page paper; "ext." marks those that are only in the extended version.

| Experiment | In the paper | Folder in `2_experiments` | Notebooks | Result files |
|---|---|---|---|---|
| Hidden against marked change (30 seeds) | Section IV-A (pilot) | `motivation` | `stage3b_repeats` | `summary.json` |
| Main experiment (seeds 200-211) | Table III, Fig. 3 | `main` | `main_part1` to `3` | `main_result.json` |
| Repeat on new seeds (900-909); transfer against forgetting | Section IV-B, IV-G; ext. Table VI, Fig. 13 | `g5` | `stage3_part1` to `3` | `stage3_result.json`, `transfer_check.json` |
| Cost along training | Fig. 4; ext. Table VII | `course_measures` | none (from the logs of the main experiment) | `course_measures.json`, `curves.json`; every seed: `paper_figures/curves_seeds.json` |
| Sequence A, B, C; periodic retraining | Table IV; ext. Fig. 6 | `final_exp` | `final_exp_part1` to `3` | `final_result.json` |
| Lower learning rates, L2-SP | Table V; ext. Fig. 7 | `stability_exp` | `stability_part1` to `3` | `stability_result.json` |
| Causal test, faster machines, EWC, joint training, sensitivity | Tables V, X (last rows), XI, XII, Fig. 6; ext. Fig. 11 | `four_exp` | `four_part1a` to `3b` | `four_result.json` |
| Tests of the assumptions: GRU, randomized training, breakdowns, independent slowdowns | Section IV-H, Table X | `rev_exp` | `rev_part1a` to `3b` | `rev_result.json` |
| Dispatching rules | Table VI | `rule_baseline` | none (CPU) | `rule_result.json`, `compare_result.json` |
| Larger factories; cost of the encoding | Table VII, Section IV-I; ext. Table XVII | `overhead_size` | none (CPU) | `size_result.json`, `overhead_result.json` |
| Brandimarte instances, agents of the main experiment | Table VIII; ext. Fig. 9 | `benchmark_exp` | none (CPU) | `bench_result.json` |
| Training on varied factories, 20 held-out instances | Tables VIII, IX, Fig. 5; ext. Fig. 9 | `varied_exp` | `pilot`, `varied_part1` to `6` | `varied_result.json`, `extra_stats.json` |
| Server assignment (no graph) | limitations | `servers` | `servers_main_part1`, `2` | `servers_result.json` |
| Effect of a change on the two encodings | Table I | `theory` | none | `shift_table.json` |
| Written values | Fig. 7 | `paper_figures` | none (from the main experiment) | `values_hist.json` |

**Names.** The method RelSpeed of the paper is called `R`, `rel` or `relative5` in the code and result files; None is `none`, Estimate is `est`.

Fig. 1 shows an example, not a result. Fig. 2 (ext. Figs. 2 and 3) is drawn in the LaTeX source. Tables I, II, IV and XVIII of the extended version describe the setting and hold no results.

The code in `main` (`fjsp.py`: simulator, `agent.py`: network and PPO) is used by all experiments on factories. The scripts find each other through the folder names, so please keep them.

## Check the numbers without a GPU

    cd 2_experiments
    pip install -r requirements.txt
    python check_paper_numbers.py                 # recomputes the numbers of the paper from the result files and prints them
    python theory/shift_table.py
    python stability_exp/analyse_stability.py
    python four_exp/analyse_four.py
    python rev_exp/analyse_rev.py rev_exp/rev_part1a_results.zip rev_exp/rev_part1b_results.zip rev_exp/rev_part2a_results.zip rev_exp/rev_part2b_results.zip rev_exp/rev_part3a_results.zip rev_exp/rev_part3b_results.zip
    python overhead_size/analyse_size.py
    python benchmark_exp/analyse_bench.py
    python varied_exp/analyse_varied.py
    python paper_figures/make_figures.py          # all data figures

With folder 4 the first analysis steps can be repeated as well, for example

    python final_exp/analyse_final.py ../4_raw_outputs_and_weights/final_exp/final_exp_part1.zip ../4_raw_outputs_and_weights/final_exp/final_exp_part2.zip ../4_raw_outputs_and_weights/final_exp/final_exp_part3.zip

`g5/analyse_stage3.py` and `g5/transfer_check.py` take the three `g5` files in the same way. `main/analyse_main.py` takes folders, so unzip the three `main` files first.
`overhead_size/size_eval.py`, `benchmark_exp/bench.py` and `paper_figures/values_hist.py` read the three `main` files from `2_experiments/main`: copy them there first.

## Repeat the training

The notebooks run on Kaggle with two T4 GPUs and contain all the code they need. `final_exp`, `stability_exp`, `four_exp` and `rev_exp` continue from the agents of the main experiment:
attach `4_raw_outputs_and_weights/input_of_later_notebooks/5e_checkpoints.zip` as input.

## Notes

- The rules for judging each experiment are in the first lines of its main script and were written before its runs. The varied-factory experiment was designed after the result on the Brandimarte instances was known.
- Every seed is included. None was removed.
- Some comments mention `PAPER_IDEA.md`, `EXPERIMENT_SPEC.md` or `DESIGN_LOG.md`. These are internal working notes and are not included.
- In the code, `rel` is R, `est` is Estimate, `none` is None, `std` is the standard change B, and `slow` or `slower` is the larger change B'.
- The published instances come from another project and keep its own licence (`3_problems_and_data/published_instances/LICENSE.txt`).
