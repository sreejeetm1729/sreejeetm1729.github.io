---
title: Publications
icon: fas fa-file-alt
order: 4
math: true
---

<style>
.pub-page {
  font-size: 16px;
  line-height: 1.65;
}

.pub-section {
  margin-bottom: 2rem;
}

.pub-entry {
  margin-bottom: 1.7rem;
}

.pub-title {
  font-weight: 700;
  font-size: 16px;
  line-height: 1.45;
  white-space: normal;
  overflow: visible;
}
.pub-authors {
  margin-top: 0.2rem;
}

.pub-venue {
  margin-top: 0.2rem;
  color: #d8a7a7;
  font-style: italic;
}

.pub-venue strong {
  color: inherit;
  font-weight: 700;
}

.pub-links a {
  text-decoration: none;
  font-weight: 400;
  margin-right: 0px;
  font-size: 14px;
  background-color: transparent !important;
  padding: 0 !important;
  border-radius: 0 !important;
}

.pub-summary {
  margin-top: 8px;
  padding: 10px 12px;
  border-left: 3px solid #e8c4bd;
  background: rgba(232, 196, 189, 0.08);
  font-size: 14px;
  line-height: 1.5;
}

.link-summary {
  color: #e8c4bd;
  font-weight: 700;
  font-size: 14px;
  background: transparent;
  border: none;
  padding: 0;
  margin: 0;
  cursor: pointer;
  font-family: inherit;
}

.link-summary:hover {
  color: #f3d7d2;
  text-decoration: underline;
}

.pub-summary-card {
  max-height: 0;
  opacity: 0;
  overflow: hidden;
  transform: translateY(-4px);
  transition: max-height 0.35s ease, opacity 0.25s ease, transform 0.25s ease;
  margin-top: 2px;
}

.pub-summary-card p {
  margin-top: 0;
}

.pub-summary-card.open {
  max-height: 2000px;
  opacity: 1;
  transform: translateY(-8px) !important;
}

.pub-summary-inner {
  margin-top: 0px;
  padding: 13px 15px;
  border-radius: 0px;
  border-left: 2px solid #f5e6b8;
  background: rgba(232, 196, 189, 0.08);
  box-shadow: 0 8px 22px rgba(0, 0, 0, 0.06);
}

.pub-summary-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
  font-size: 13px;
  font-weight: 800;
  color: #e8c4bd;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.pub-summary-close {
  border: none;
  background: transparent;
  color: #999;
  font-size: 18px;
  cursor: pointer;
  padding: 0;
  line-height: 1;
}

.pub-summary-close:hover {
  color: #e8c4bd;
}

.pub-summary-text {
  font-size: 14px;
  line-height: 1.55;
}

.pub-summary-text strong {
  color: #e8c4bd;
}
/* smooth matte dark-mode palette */

.link-summary {
  color: #f5e6b8;
  background-color: rgba(5, 92, 9, 0.96);
}

.link-paper {
  color: #b7d3f2;
  background-color: rgba(100, 125, 236, 0.13);
}

.link-proceedings {
  color: #cbbff0;
  background-color: rgba(203, 191, 240, 0.13);
}

.link-poster {
  color: #e8bfd2;
  background-color: rgba(192, 158, 174, 0.13);
}

.link-slides {
  color: #bfe3cf;
  background-color: rgba(230, 92, 12, 0.13);
}

.link-code {
  color: #b8e3e8;
  background-color: rgba(19, 199, 219, 0.13);
}

.link-project {
  color: #e8c4bd;
  background-color: rgba(232, 196, 189, 0.13);
}

.link-workshop {
  color: #0891b2;
  text-decoration: none;
  font-weight: 500;
  background-color: transparent;
  padding: 0;
  border-radius: 0;
}

.link-workshop:hover {
  text-decoration: underline;
  filter: none;
}

.pub-links a:hover,
.link-workshop:hover {
  filter: brightness(1.15);
  text-decoration: none;
}

.workshop-entry {
  margin-bottom: 0.8rem;
}
</style>

<div class="pub-page">

<div class="pub-note">
  <strong>Comments on Publication Venues.</strong>
  The category “Selective ML/CS Conferences <span style="color:#e8c4bd;">[\(C^{*}\)]</span>” refers to papers published in highly selective machine learning and computer science venues, such as <em>NeurIPS</em>, <em>ICML</em>, <em>ICLR</em>, and <em>AISTATS</em>, typically with acceptance rates below 25%. These tend to be long papers of at least the same quality as typical journal papers in quality and rigor. <span style="color:#e8c4bd;">[\(C\)]</span> denotes flagship control conferences, such as the <em>IEEE Conference on Decision and Control (CDC)</em>, the <em>American Control Conference (ACC)</em>, <em>Learning for Dynamics and Control (L4DC)</em>, and the <em>European Control Conference (ECC)</em>, while <span style="color:#e8c4bd;">[\(J\)]</span> denotes journals, such as <em>IEEE Transactions on Automatic Control (TAC)</em>, <em>Automatica</em>, the <em>Journal of Machine Learning Research (JMLR)</em>, <em>Transactions on Machine Learning Research (TMLR)</em>, and <em>IEEE Control Systems Letters (L-CSS)</em>. 
</div>

<div class="pub-section">

<h2><span style="font-size: 1rem;">♦️</span>Peer-Reviewed Conferences</h2>

<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(C_{14}^{*}\)]</span>
  <strong>Sreejeet Maity</strong> and Aritra Mitra,
  “<strong>Corruption-Tolerant Optimal Asynchronous Q-Learning</strong>”, in
  <span class="pub-venue" style="display: inline;">
    <em>International Conference on Machine Learning (ICML)</em>, 2026.
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('icml2026-summary')">Abstract</a>]
    [<a class="link-paper" href="https://proceedings.mlr.press/v306/maity26a.html">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/ICML2026-RobustAsyncQ-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href="https://icml.cc/media/icml-2026/Slides/64666.pdf">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Robust-Asynchronous-Q-Learning-with-Markovian-Data">Code</a>]
  </div>
</div>


<div id="icml2026-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('icml2026-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      We study the problem of learning the optimal policy in a discounted, infinite-horizon reinforcement learning (RL) setting in the presence of adversarially corrupted rewards. To address this problem, we develop a novel robust variant of the Q-learning algorithm and analyze it under the challenging asynchronous sampling model with time-correlated data. Despite corruption, we prove that the finite-time guarantees of our approach match existing bounds, up to an additive term that scales with the fraction of corrupted samples. We also establish an information-theoretic lower bound, revealing that our guarantees are near-optimal. Notably, our algorithm is agnostic to the underlying reward distribution and provides the first finite-time robustness guarantees for asynchronous Q-learning. A key element of our analysis is a refined Azuma-Hoeffding inequality for almost-martingales, which may have broader applicability in the study of RL algorithms.
    </div>
  </div>
</div>

<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(C_{13}^{*}\)]</span>
  <strong>Sreejeet Maity</strong> and Aritra Mitra,
  “<strong>Adversarially-Robust TD Learning with Markovian Data: Finite-Time Rates and Fundamental Limits</strong>”, in
  <span class="pub-venue" style="display: inline;">
    <em>International Conference on Artificial Intelligence and Statistics (AISTATS)</em>, 2025.
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('aistats2025-summary')">Abstract</a>]
    [<a class="link-paper" href="https://proceedings.mlr.press/v258/maity25a.html">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/AISTATS2025-RobustTD-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href="https://github.com/sreejeetm1729/Adversarially-Robust-TD-Learning-with-Markovian-Data/blob/main/AISTATS%20Slides.pdf">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Adversarially-Robust-TD-Learning-with-Markovian-Data">Code</a>]
  </div>
</div>
<div id="aistats2025-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('aistats2025-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      One of the most basic problems in reinforcement learning (RL) is policy evaluation: estimating the long-term return, i.e., value function, corresponding to a given fixed policy. The celebrated Temporal Difference (TD) learning algorithm addresses this problem, and recent work has investigated finite-time convergence guarantees for this algorithm and variants thereof. However, these guarantees hinge on the reward observations being always generated from a well-behaved (e.g., sub-Gaussian) true reward distribution. Motivated by harsh, real-world environments where such an idealistic assumption may no longer hold, we revisit the policy evaluation problem from the perspective of adversarial robustness. In particular, we consider a Huber-contaminated reward model where an adversary can arbitrarily corrupt each reward sample with a small probability ϵ. Under this observation model, we first show that the adversary can cause the vanilla TD algorithm to converge to any arbitrary value function. We then develop a novel algorithm called Robust-TD and prove that its finite-time guarantees match that of vanilla TD with linear function approximation up to a small O(ϵ) term that captures the effect of corruption. We complement this result with a minimax lower bound, revealing that such an additive corruption-induced term is unavoidable. To our knowledge, these results are the first of their kind in the context of adversarial robustness of stochastic approximation schemes driven by Markov noise. The key new technical tool that enables our results is an analysis of the Median-of-Means estimator with corrupted, time-correlated data that might be of independent interest to the literature on robust statistics.
    </div>
  </div>
</div>
<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(C_{12}\)]</span>
  <strong>Sreejeet Maity</strong> and Aritra Mitra,
  “<strong>Robust Asynchronous Q-Learning under Reward and State Corruption via Batching</strong>”, in
  <span class="pub-venue" style="display: inline;">
    <em>IEEE Conference on Decision and Control (CDC)</em>, 2026.
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('cdc2026-summary')">Abstract</a>]
    [<a class="link-paper" href="https://arxiv.org/pdf/2607.20822">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/CDC2026-BatchedRobustQ-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href="https://github.com/sreejeetm1729/Robust-Asynchronous-Q-Learning-under-Reward-and-State-Corruption-via-Batching/blob/main/CDC26-PPT.pdf">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Robust-Asynchronous-Q-Learning-under-Reward-and-State-Corruption-via-Batching">Code</a>]
  </div>
</div>

<div id="cdc2026-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('cdc2026-summary')">×</button>
    </div>
    <div class="pub-summary-text">
       Motivated by reinforcement learning in harsh environments, we consider the problem of learning an optimal policy subject to adversarially corrupted feedback. Specifically, at each time-step, an adversary can perturb both the reward and state observations of the learner following the Huber contamination model. To defend against such data corruption, we propose BR-Async-Q: a novel, epoch-based, robust Q-learning algorithm built upon two key ideas: (i) partitioning the online data stream into batches to reduce variance, and (ii) constructing robust estimates of the Bellman optimality operator using such batched data. We prove a high-probability error bound for BR-Async-Q that matches that for vanilla Q-learning, up to a small additive term that scales with the fraction of corrupted samples. To our knowledge, this provides the first robustness guarantee for asynchronous Q-learning subject to both reward and state corruption. Furthermore, when only rewards are corrupted, the dependence of our algorithm’s bound on the corruption fraction is minimax optimal.
    </div>
  </div>
</div>

<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(C_{11}\)]</span>
  <strong>Sreejeet Maity</strong> and Aritra Mitra,
  “<strong>Robust Q-Learning under Corrupted Rewards</strong>”, in
  <span class="pub-venue" style="display: inline;">
    <em>IEEE Conference on Decision and Control (CDC)</em>, 2024.
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('cdc2024-summary')">Abstract</a>]
    [<a class="link-paper" href="https://arxiv.org/pdf/2409.03237">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/CDC2024-RobustQ-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href="https://github.com/sreejeetm1729/Robust-Q-Learning-under-Corrupted-Rewards/blob/main/CDC_Presentation_Slides.pdf">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Robust-Q-Learning-under-Corrupted-Rewards">Code</a>]
  </div>
</div>
<div id="cdc2024-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('cdc2024-summary')">×</button>
    </div>
    <div class="pub-summary-text">
       Recently, there has been a surge of interest in analyzing the non-asymptotic behavior of model-free reinforcement learning algorithms. However, the performance of such algorithms in non-ideal environments - such as in the presence of corrupted rewards - is poorly understood. Motivated by this gap, we investigate the robustness of the celebrated Q-learning algorithm to a strong-contamination attack model, where an adversary can arbitrarily perturb a small fraction of the observed rewards. We start by proving that such an attack can cause the vanilla Q-learning algorithm to incur arbitrarily large errors. We then develop a novel robust synchronous Q-learning algorithm that uses historical reward data to construct robust empirical Bellman operators at each time step. Finally, we prove a finite-time convergence rate for our algorithm that matches known state-of-the-art bounds (in the absence of attacks) up to a small inevitable error term that scales with the adversarial corruption fraction.
    </div>
  </div>
</div>
<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(C_{10}\)]</span>
  <strong>Sreejeet Maity</strong> and Aritra Mitra,
  “<strong>Robust Federated Q-Learning with Almost No Communication</strong>”, in
  <span class="pub-venue" style="display: inline;">
    <em>American Control Conference (ACC)</em>, 2026.
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('acc2026-1-summary')">Abstract</a>]
    [<a class="link-paper" href="https://arxiv.org/pdf/2609.20174">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/ACC26-DistRobustQ-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href="https://github.com/sreejeetm1729/Robust-Federated-Q-Learning-with-Almost-No-communication/blob/main/ACC%202026%20DisRobQ-ppt.pdf">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Robust-Federated-Q-Learning-with-Almost-No-communication">Code</a>]
  </div>
</div>
<div id="acc2026-1-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('acc2026-1-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      We consider a federated reinforcement learning setting involving M agents, all of whom interact with a common Markov Decision Process (MDP). The agents exchange information via a central server to learn the optimal value function. Our goal is to understand to what extent one can hope for collaborative sample-complexity speedups in such a setting, when a small fraction of the agents are adversarial and can act arbitrarily. To that end, we propose Robust Fed-Q, a federated Q-learning algorithm that blends ideas from both model-based and model-free RL, along with the median-of-means device from robust statistics. We prove that despite corruption, with high-probability, Robust Fed-Q (i) guarantees exact convergence to the optimal value function in the limit of infinite samples, and (ii) enjoys near-optimal finite-time rates that benefit from collaboration. In addition, our approach requires just constant rounds of communication to achieve each of the above guarantees, a feature of independent interest in FL where communication is the major bottleneck.
    </div>
  </div>
</div>
<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(C_9\)]</span>
  <strong>Sreejeet Maity</strong><sup>†</sup>, Feng Zhu, Robert Heath, and Aritra Mitra,
  “<strong>Variance-Reduced Q-Learning over Static and Time-Varying Networks</strong>”, in
  <span class="pub-venue" style="display: inline;">
    <em>American Control Conference (ACC)</em>, 2026.
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('acc2026-2-summary')">Abstract</a>]
    [<a class="link-paper" href="https://arxiv.org/pdf/2607.21876">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/VRDQ-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href="https://github.com/sreejeetm1729/Variance-Reduced-Decentralized-Q-Learning-over-Static-and-Time-Varying-Networks/blob/main/ACC-VRDQ.pdf">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Variance-Reduced-Decentralized-Q-Learning-over-Static-and-Time-Varying-Networks">Code</a>]
  </div>
</div>
<div id="acc2026-2-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('acc2026-2-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      We investigate a decentralized reinforcement learning problem involving multiple agents that interact with the same Markov Decision Process (MDP). The agents can exchange information over a network to collectively learn the optimal state-action value function. For this setting, we introduce a novel epoch-based distributed Q-learning algorithm called VRDQ, where within each epoch, agents locally estimate the Bellman optimality operator and diffuse information using a consensus-based protocol. For both static and time-varying networks, we establish high-probability finite-time convergence rates for VRDQ that enjoy linear speedups from collaboration. Crucially, we prove that such speedups in sample-complexity require only \(\tilde{O}(1)\) communication, substantially improving upon the communication costs in prior work.
    </div>
  </div>
</div>

<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
    <span style="color:#e8c4bd;">[\(C_8\)]</span>
    <strong>Sreejeet Maity</strong>, Aritra Mitra,
    “<strong>Adaptive Quantization Preserves Fast Convergence in Temporal-Difference Learning</strong>”,
    <span class="pub-venue" style="display: inline;">
      <em>Under Review at European Control Conference (ECC), 2027.</em>
    </span>
  </div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('ecc27-summary')">Abstract</a>]
    [<a class="link-paper" href="https://arxiv.org/pdf/2611.12878">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/QuantizedTD-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href=" https://example.com">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Adaptive-Quantization-Preserves-Fast-Rates-for-TD-Learning-over-Rate-Limited-Channels">Code</a>]
  </div>
</div>
<div id="ecc27-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color:#f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('ecc27-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      Motivated by reinforcement learning subject to communication constraints, we study a policy evaluation problem with linear function approximation over a rate-limited channel. In our setup, an agent interacting with an unknown environment (modeled as a Markov Decision Process) transmits quantized estimates of a temporal-difference (TD) learning update direction to a server over a finite-capacity channel. Our goal is to investigate to what extent one can preserve the statistical convergence rates achievable when the channel has infinite capacity. To that end, we propose a new algorithm called Batched Adaptively Quantized TD (BAQ-TD), which uses batching to reduce the variance of the transmitted information, and adaptive quantization to encode innovations. We prove a high-probability finite-time error bound for BAQ-TD, and show that, above a certain finite channel capacity, BAQ-TD preserves the convergence rate of unquantized TD up to logarithmic factors. Specifically, for a d-dimensional value function parameter, we establish that transmitting a total of O(dlog(T)) bits over a horizon of length T suffices to achieve the order-optimal rate, marking an exponential improvement in communication-complexity over prior work.
    </div>
  </div>
</div>
<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
    <span style="color:#e8c4bd;">[\(C_7\)]</span>
    <strong>Sreejeet Maity</strong>, Sukanya Modak, Leonardo F. Toso,
    “<strong>Adaptive Memory for Online Reinforcement Learning
under Sparse Model Changes</strong>”,
    <span class="pub-venue" style="display: inline;">
      <em>Under Review at European Control Conference (ECC), 2027.</em>
    </span>
  </div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('ecc272-summary')">Abstract</a>]
    [<a class="link-paper" href="https://arxiv.org/pdf/2611.21879">Paper</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/DeployQ-1page-finalv.pdf' | relative_url }}">Summary</a>]
    [<a class="link-slides" href="https://example.com">Slides</a>]
    [<a class="link-code" href="https://github.com/sreejeetm1729/Adaptive-Memory-for-Online-RL-under-Sparse-Model-Changes">Code</a>]
  </div>
</div>
<div id="ecc272-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color:#f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('ecc272-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      We study the discounted reinforcement learning (RL) problem in a setting where the underlying environment changes between deployments. Each deployment provides H observations from a fixed MDP. The reward function and transition kernel are fixed within each deployment. Across deployments, at most an ϵ > 0 fraction of the reward and transition kernel entries may change. In this setting, learning each model to deploy from scratch may discard useful observations from past deployments, whereas pooling all past observations can bias the estimates of entries that have already changed. We then propose an algorithm that for each state and action pair, selects how much history to reuse to estimate the reward and probabilities of the next state. We start with observations from the current deployment and add earlier deployment observations one at a time, the most recent first. After each addition, we check whether a single average reward agrees with the estimates from all histories considered until that point. We apply the same check to the distribution of next states. For each estimate, we leverage the last history that passes these aforementioned checks. The optimal control policy is then computed on top of the fitted MDP. We characterize the average gap between the optimal return and the return of the learner's policies over a finite number of deployments. 
    </div>
  </div>
</div>

<div class="pub-section">
<h2><span style="font-size: 1rem;">♦️</span>Selected Journals</h2>
<div class="pub-entry">

  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(J_6\)]</span>
  <strong>Sreejeet Maity</strong> and Aritra Mitra,
  “<strong>Learning from Unreliable Trajectories: Adversarially-Robust Federated Q-Learning</strong>”,
  <span class="pub-venue" style="display: inline;">
    <em>Under Review at Journal of Machine Learning Research (JMLR).</em>
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('jmlr-summary')">Abstract</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/RobustAsyncFedQ-Summary.pdf' | relative_url }}">Summary</a>]
    [<a class="link-paper" href="https://arxiv.org/pdf/2610.06918">Paper</a>]
  </div>
</div>

<div id="jmlr-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('jmlr-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      We study federated reinforcement learning in which multiple agents interact with a common Markov decision process and communicate through a central server to collaboratively learn the optimal state-action value function. Our goal is to understand whether the sample-efficiency benefits of collaboration can be retained when a fraction of the agents behave adversarially and transmit arbitrarily corrupted
information. To address this problem, we introduce Robust Async-Fed-Q, an epoch-based federated learning algorithm that combines variance-reduced estimation of the Bellman optimality operator at the agents with robust aggregation at the server. We establish high-probability finite-time guarantees showing that the proposed method preserves the statistical gains of collaboration among the honest agents while tolerating adversarial corruption. In particular, the effect of the adversarial agents decreases as the amount of data collected by each honest agent grows and eventually vanishes in the infinite-sample
limit. We complement these guarantees with information-theoretic lower bounds that characterize the unavoidable statistical cost of adversarial corruption, leading to the first nearly matching upper and lower bounds for adversarially robust federated reinforcement learning. We further extend our framework to accommodate single-trajectory Markovian sampling and heterogeneous partial coverage, where different agents may explore different regions of the state-action space and learning relies on their collective coverage. Finally, our epoch-based design substantially improves the best known communication complexity for federated Q-learning under asynchronous sampling.
    </div>
  </div>
</div>

  <div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(J_5\)]</span>
  <strong>Sreejeet Maity</strong><sup>†</sup>, Feng Zhu, Robert Heath, Aritra Mitra,
  “<strong>Decentralized Q-learning with Asynchronous Sampling and Partial Coverage</strong>”,
  <span class="pub-venue" style="display: inline;">
    <em>Under Review at IEEE Transactions in Signal Processing (TSP).</em>
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('tsp-summary')">Abstract</a>]
    [<a class="link-poster" href="{{ '/assets/research/one-page-abstracts/AVRDQ-Summary.pdf' | relative_url }}">Summary</a>]
    [<a class="link-paper" href="https://www.example.com">Paper</a>]
  </div>
</div>
<div id="tsp-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('tsp-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      We investigate a decentralized reinforcement learning problem where multiple agents interact with the same Markov decision process (MDP). The goal is to collectively learn the optimal state-action value function by exchanging information over a network. Motivated by practical considerations, we consider an asynchronous sampling model, where each agent observes only a single state-action pair at every time-step. For this setting, we introduce a novel epoch-based decentralized Q-learning algorithm named AVRDQ, in which agents locally estimate the Bellman optimality operator and diffuse information using a consensus-based protocol. We further extend our framework to partial state-action coverage, where different agents may observe different subsets of the stateaction space. In both settings, we establish high-probability finite-time convergence guarantees for AVRDQ that exhibit linear collaborative speedups. To the best of our knowledge, this is the first work to simultaneously achieve linear collaborative speedups and poly-logarithmic communication complexity for decentralized Q-learning under asynchronous sampling, with guarantees further extending to partial state-action coverage.
    </div>
  </div>
</div>

<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
    <span style="color:#e8c4bd;">[\(J_4\)]</span>
    Leonardo Felipe Toso, <strong>Sreejeet Maity</strong>, James Anderson, Aritra Mitra,
    “<strong>Value Function Representation for Adversarially Robust Federated TD Learning</strong>”,
    <span class="pub-venue" style="display: inline;">
      <em>Under Review at Transactions on Machine Learning Research (TMLR).</em>
    </span>
  </div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('tmlr-summary')">Abstract</a>]
    [<a class="link-poster" href="https://example.com">Summary</a>]
    [<a class="link-paper" href="https://www.example.com">Paper</a>]
  </div>
</div>
<div id="tmlr-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color:#f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('tmlr-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      <!-- Add summary here. -->
    </div>
  </div>
</div>


<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
    <span style="color:#e8c4bd;">[\(J_3\)]</span>
    <strong>Sreejeet Maity</strong>, Aritra Mitra,
    “<strong>Towards Minimax-Optimal Asynchronous Q-Learning from Corrupted Markovian Data</strong>”,
    <span class="pub-venue" style="display: inline;">
      <em>Under Review at Automatica.</em>
    </span>
  </div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('automatica-summary')">Abstract</a>]
    [<a class="link-poster" href="https://example.com">Summary</a>]
    [<a class="link-paper" href="https://www.example.com">Paper</a>]
  </div>
</div>

<div id="automatica-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color:#f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('automatica-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      <!-- Add summary here. -->
    </div>
  </div>
</div>
<div class="pub-title" style="font-weight: normal;">
  <span style="color:#e8c4bd;">[\(J_2\)]</span>
  <strong>Sreejeet Maity</strong>, Leonardo Felipe Toso,
  “<strong>Geometric Limits and Finite-Sample Guarantees for Certifying Safe Control from Corrupted Calibration Data</strong>”,
  <span class="pub-venue" style="display: inline;">
    <em>Under Review at IEEE Control Systems Letters (L-CSS).</em>
  </span>
</div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('lcss-summary')">Abstract</a>]
    [<a class="link-poster" href="https://example.com">Summary</a>]
    [<a class="link-paper" href="https://www.example.com">Paper</a>]
  </div>
</div>
<div id="lcss-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color: #f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('lcss-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      Corrupted calibration data can prevent safety certification
even when every candidate plant admits a safe controller.
We study this problem for continuous-time affine systems
with an unknown constant drift, a prescribed polytopic
safe set, and bounded inputs. Calibration measurements
take one of $L$ known values, and their clean mean
determines the drift. Reports follow an \(\epsilon\)-Huber
contamination model whose contaminating distribution may
depend on past observations. We characterize a critical
contamination level \(\epsilon_\star\) through statistical
indistinguishability and compatibility of admissible
boundary inputs. At and above this level, no learner can
uniformly return a safe controller with arbitrarily high
probability, regardless of sample size. Below it, we
construct a confidence polytope and solve vertex linear
programs to synthesize a safe feedback. The procedure
returns a safe controller with probability at least
\(1-\delta\) using
\(\mathcal{O}\!\left(L\log(L/\delta)/
(\epsilon_\star-\epsilon)^2\right)\) reports,
without requiring knowledge of \(\epsilon_\star\).
A general sample-complexity lower bound establishes
matching gap and confidence dependence for fixed
instances near a threshold \(\epsilon_\star\).
  </div>
  </div>
</div>

<div class="pub-entry">
  <div class="pub-title" style="font-weight: normal;">
    <span style="color:#e8c4bd;">[\(J_1\)]</span>
    <strong>Sreejeet Maity</strong>, Aritra Mitra,
    “<strong>Towards Finite-Time Robust Policy Evaluation under Complete Feedback Corruption: Near-Optimality via Batching</strong>”,
    <span class="pub-venue" style="display: inline;">
      <em>Under Review at Transactions on Machine Learning Research (TMLR).</em>
    </span>
  </div>
  <div class="pub-links">
    [<a class="link-summary" href="javascript:void(0);" onclick="togglePubSummary('tmlr1a-summary')">Abstract</a>]
    [<a class="link-poster" href="https://example.com">Summary</a>]
    [<a class="link-paper" href="https://www.example.com">Paper</a>]
  </div>
</div>
<div id="tmlr1a-summary" class="pub-summary-card">
  <div class="pub-summary-inner">
    <div class="pub-summary-header">
      <span style="color:#f5e6b8;">Abstract</span>
      <button class="pub-summary-close" onclick="togglePubSummary('tmlr1a-summary')">×</button>
    </div>
    <div class="pub-summary-text">
      <!-- Add summary here. -->
    </div>
  </div>
</div>

<div class="pub-section">

<h2><span style="font-size: 1rem;">♠️</span> Workshop and Symposium Presentations</h2>

<div class="workshop-list">

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_8\)]</span>
    <strong>Learning from Unreliable Data: Promise and Fundamental Limits</strong>,
    <a class="link-workshop" href="https://engr.ncsu.edu/applied-ai/events/symposium/">Applied AI Symposium 2026</a>.
  </div>

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_7\)]</span>
    <strong>Multi-Agent Robust FRL with Sparse Communication</strong>,
    <a class="link-workshop" href="https://engr.ncsu.edu/robotics/#symposium">NCSU Robotics Symposium 2026</a>.
  </div>

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_6\)]</span>
    <strong>Agnostic Q-Learning under corrupted Feedback</strong>,
    <a class="link-workshop" href="https://neurips.cc/virtual/2025/workshop/109580">NeurIPS 2025 Reliable ML Workshop</a>.
  </div>

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_5\)]</span>
    <strong>Robust Federated RL with Byzantine Agents</strong>,
    <a class="link-workshop" href="https://engr.ncsu.edu/applied-ai/events/symposium/">Applied AI Symposium 2025</a>,
    <a class="link-workshop" href="https://nescw.org/">NESCW 2026</a>.
  </div>

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_4\)]</span>
    <strong>Theoretical Limits of Robust TD Learning</strong>,
    <a class="link-workshop" href="https://ny-rl.com/">New York RL Workshop, NYRL 2025, Amazon</a>.
  </div>

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_3\)]</span>
    <strong>Towards Finite-Time Theory for Adversarially-Robust RL</strong>,
    <a class="link-workshop" href="https://nescw.org/">NESCW 2025</a>.
  </div>

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_2\)]</span>
    <strong>Adversarially-Robust Deep Q-Network for Algorithmic Trading</strong>,
    <a class="link-workshop" href="https://sites.google.com/ncsu.edu/mlss2025">MLSS 2025, NCSU</a>.
  </div>

  <div class="workshop-entry">
    <span style="color:#e8c4bd;">[\(W_1\)]</span>
    <strong>Robust Algorithms for Adversarial Reinforcement Learning</strong>,
    <a class="link-workshop" href="https://engr.ncsu.edu/applied-ai/events/symposium/">Applied AI Symposium 2024</a>.
  </div>

</div>

<div class="pub-section">

<h2><span style="font-size: 1rem;">♣️</span> Selected Invited Talks or Seminars</h2>

<div class="workshop-list">

  <div class="workshop-entry">
    <div>
      <span style="color:#e8c4bd;">[\(S_3\)]</span>
      <strong>Finite-Time Rates for Adversarially-Robust Reinforcement Learning</strong>
    </div>
    <div style="margin-left: 2.5rem;">
      <strong>Venue:</strong>
      <span style="color:#e6c98f;">
        CORAL Seminar, North Carolina State University (Spring 2026)
      </span>
    </div>
    <div style="margin-left: 2.5rem;">
      <strong>Host:</strong><a href="https://ece.ncsu.edu/research/mlai/"
     target="_blank" rel="noopener noreferrer"
     style="color:#0891b2; text-decoration:none;">
   Machine Learning and AI Faculty
  </a>, ECE Department, North Carolina State University.
    </div>
  </div>

  <div class="workshop-entry">
    <div>
      <span style="color:#e8c4bd;">[\(S_2\)]</span>
      <strong>Unreliable Collaboration at Scale: Near-Optimal Adversarial Federated RL</strong>
    </div>
    <div style="margin-left: 2.5rem;">
      <strong>Venue:</strong>
      <span style="color:#e6c98f;">
        Computer Science Departmental Talk, North Carolina State University (Fall 2026)
      </span>
    </div>
    <div style="margin-left: 2.5rem;">
      <strong>Host:</strong> <a href="https://csc.ncsu.edu/people/mchi/"
     target="_blank" rel="noopener noreferrer"
     style="color:#0891b2; text-decoration:none;">
    Prof. Min Chi
  </a>, Department of Computer Science, North Carolina State University.
    </div>
  </div>

  <div class="workshop-entry">
    <div>
      <span style="color:#e8c4bd;">[\(S_1\)]</span>
      <strong>Learning When the Data Lies: Promise and Fundamental Limits</strong>
    </div>
    <div style="margin-left: 2.5rem;">
      <strong>Venue:</strong>
      <span style="color:#e6c98f;">
        Columbia University, New York (Spring 2027)
      </span>
    </div>
    <div style="margin-left: 2.5rem;">
      <strong>Host:</strong><a href="https://www.columbia.edu/~ja3451/"
     target="_blank" rel="noopener noreferrer"
     style="color:#0891b2; text-decoration:none;">
    Prof. James Anderson
  </a>, Department of Electrical Engineering, Columbia University.
    </div>
  </div>

</div>

<div class="pub-section">
  <h2><span style="font-size: 1rem;">♥️</span> Ph.D. Thesis</h2>
  <div class="pub-entry">
    <div class="pub-title" style="font-weight: normal;">
    <span style="color:#e8c4bd;">[\(T\)]</span>
      <strong>Towards a Finite-Time Theory of Adversarially Robust Reinforcement Learning: Algorithms, Guarantees, and Fundamental Limits</strong>,
      <span class="pub-venue" style="display: inline;">
        <em>(Ongoing; Expected Completion: December 2027).</em>
      </span>
    </div>
  </div>
</div>

<script>
  function togglePubSummary(id) {
    const card = document.getElementById(id);
    if (!card) return;
    card.classList.toggle("open");
  }
</script>
