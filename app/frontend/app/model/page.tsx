import type { Metadata } from "next";
import { EarlyUnavailable } from "../../components/early-common";
import { ServerError } from "../../components/server-error";
import { PageHeader, Status, Table } from "../../components/ui";
import { count, decimal, meanAndStd, metricModelName, modelName, percent, publishedLink } from "../../lib/format";
import { isEarlyUnavailable } from "../../lib/early";
import { getEarlySummary, getMetrics } from "../../lib/metrics";
import type { RingRecall } from "../../lib/types";

export const metadata: Metadata = { title: "Model card" };

const ringRecall = (ring: RingRecall) => `${count(ring.n_caught)} of ${count(ring.n_evaluable)} (${percent(ring.value)})`;

export default async function ModelCard() {
  const [result, early] = await Promise.all([getMetrics(), getEarlySummary()]);
  const models = result.ok ? Object.entries(result.data.models) : [];
  const published = result.ok ? Object.entries(result.data.published) : [];
  return (
    <>
      <PageHeader title="Model card">
        {result.ok ? <>Default model · <strong>{modelName(result.data.default_model)}</strong></> : "Architecture, training protocol and evaluation limits."}
      </PageHeader>
      <section className="glow-panel light-cobalt panel" aria-labelledby="architectures">
        <h2 id="architectures">Architectures</h2>
        <div className="prose-grid">
          <article>
            <h3>Multi-PNA+EU</h3>
            <p>IBM&apos;s model represents accounts as nodes and transfers as directed edges. Principal Neighbourhood Aggregation (PNA) combines several neighbourhood statistics and scales them by degree.</p>
            <p>Reverse message passing distinguishes money coming in from money going out. Port numbers distinguish connections to different neighbours, ego IDs mark the target accounts, and edge updates refine the representation of each transfer before classification.</p>
          </article>
          <article>
            <h3>MEGA-PNA</h3>
            <p>MEGA first aggregates parallel transfers for each ordered pair of accounts. That step preserves per-neighbour information about repeated transfers and their attributes.</p>
            <p>PNA then combines the summaries across neighbours. The two-stage aggregation is permutation equivariant, so renumbering or reordering transfers does not change the corresponding predictions.</p>
          </article>
        </div>
      </section>
      <section className="glow-panel light-cobalt panel" aria-labelledby="training">
        <h2 id="training">Training and evaluation</h2>
        <div className="prose">
          <p>The temporal split uses whole days: 1–6 Sep 2022 for training, 7–8 Sep for validation and 9–18 Sep for test, which is <span className="mono">64%</span>, <span className="mono">19%</span> and <span className="mono">17%</span> of the transactions. The headline metric is minority-class test F1 using argmax. The tuned decision threshold is chosen on validation and evaluated separately on test.</p>
        </div>
        {!result.ok ? <ServerError message={result.message} /> : models.length ? (
          <>
            <div className="prose">
              <p>Test F1 uses a 0.5 cut-off, as in the papers. The tail is the dense run of laundering from 11 Sep 2022.</p>
            </div>
            <Table label="Model results on the test days">
              <thead>
                <tr>
                  <th scope="col">Model</th><th scope="col">Seeds</th>
                  <th scope="col" className="numeric">Test F1 (%)</th><th scope="col" className="numeric">Tuned F1 (%)</th>
                  <th scope="col" className="numeric">F1 without tail (%)</th><th scope="col" className="numeric">Precision</th>
                  <th scope="col" className="numeric">Recall</th><th scope="col" className="numeric">PR-AUC</th>
                  <th scope="col" className="numeric">Threshold</th>
                </tr>
              </thead>
              <tbody>{models.map(([key, model]) => (
                <tr key={key}>
                  <th scope="row">{metricModelName(key, model.n_seeds)}</th>
                  <td><span className="mono">{count(model.n_seeds)}</span> {model.n_seeds === 1 ? "seed" : "seeds"}{model.preliminary && " · Preliminary"}</td>
                  <td className="numeric">{meanAndStd(model.f1_argmax_mean, model.f1_argmax_std)}</td>
                  <td className="numeric">{meanAndStd(model.f1_tuned_mean, model.f1_tuned_std)}</td>
                  <td className="numeric">{meanAndStd(model.f1_no_tail_argmax_mean, model.f1_no_tail_argmax_std)}</td>
                  <td className="numeric">{decimal(model.precision_mean)}</td>
                  <td className="numeric">{decimal(model.recall_mean)}</td>
                  <td className="numeric">{decimal(model.pr_auc_mean)}</td>
                  <td className="numeric">{decimal(model.threshold)}</td>
                </tr>
              ))}</tbody>
            </Table>
          </>
        ) : <Status>No training runs are available.</Status>}
      </section>
      <section className="glow-panel light-cobalt panel" aria-labelledby="rings">
        <h2 id="rings">Mule rings</h2>
        {!result.ok ? <ServerError message={result.message} /> : (
          <>
            <Table label="Ring recall">
              <thead>
                <tr><th scope="col">Recipe</th><th scope="col">Criterion</th><th scope="col" className="numeric">With tail</th><th scope="col" className="numeric">Without tail</th></tr>
              </thead>
              <tbody>{(["A", "B"] as const).map((recipe) => (
                <tr key={recipe}>
                  <th scope="row">Recipe {recipe}</th>
                  <td>{result.data.rings[recipe].criterion}</td>
                  <td className="numeric">{ringRecall(result.data.rings[recipe])}</td>
                  <td className="numeric">{ringRecall(result.data.rings[`${recipe}_no_tail`])}</td>
                </tr>
              ))}</tbody>
            </Table>
            <p>Account precision at 1%: <span className="mono">{percent(result.data.rings.account_precision_at_1pct)}</span></p>
          </>
        )}
      </section>
      <section className="glow-panel light-emerald panel" aria-labelledby="early-model">
        <h2 id="early-model">Early-warning model</h2>
        {!early.ok ? isEarlyUnavailable(early) ? <EarlyUnavailable /> : <ServerError message={early.message} /> : (
          <>
            <div className="prose">
              <p>This model only uses transfers that happened before each scored transfer, so its alerts could have been raised at the time. The GNN scores above use the whole test window, including transfers made after the one being scored.</p>
            </div>
            <Table label="Early-warning model results on the test days">
              <thead>
                <tr>
                  <th scope="col" className="numeric">Test F1 (%)</th><th scope="col" className="numeric">F1 without tail (%)</th>
                  <th scope="col" className="numeric">F1 with context rule (%)</th><th scope="col" className="numeric">Precision</th>
                  <th scope="col" className="numeric">Recall</th><th scope="col" className="numeric">PR-AUC</th>
                  <th scope="col" className="numeric">Threshold</th><th scope="col" className="numeric">Lower threshold</th>
                </tr>
              </thead>
              <tbody><tr>
                <td className="numeric">{decimal(early.data.model.test_f1)}</td>
                <td className="numeric">{decimal(early.data.model.test_f1_no_tail)}</td>
                <td className="numeric">{decimal(early.data.model.test_f1_ctx)}</td>
                <td className="numeric">{decimal(early.data.model.precision)}</td>
                <td className="numeric">{decimal(early.data.model.recall)}</td>
                <td className="numeric">{decimal(early.data.model.pr_auc)}</td>
                <td className="numeric">{decimal(early.data.model.threshold)}</td>
                <td className="numeric">{decimal(early.data.model.threshold_low)}</td>
              </tr></tbody>
            </Table>
            <h3>Top features by gain share</h3>
            <Table label="Early-warning features by gain share">
              <thead><tr><th scope="col">Feature</th><th scope="col" className="numeric">Gain share</th></tr></thead>
              <tbody>{[...early.data.features].sort((a, b) => b.gain_share - a.gain_share).slice(0, 10).map((feature) => (
                <tr key={feature.feature}>
                  <th scope="row">{feature.label}</th><td className="numeric">{percent(feature.gain_share)}</td>
                </tr>
              ))}</tbody>
            </Table>
          </>
        )}
      </section>
      <section className="glow-panel light-cobalt panel" aria-labelledby="benchmark">
        <h2 id="benchmark">Published comparison</h2>
        {published.length ? (
          <Table label="Published comparison">
            <thead><tr><th scope="col">Model</th><th scope="col" className="numeric">HI-Small F1 (%)</th><th scope="col">Source</th></tr></thead>
            <tbody>{published.map(([key, value]) => (
              <tr key={key}>
                <th scope="row">{key === "mega_pna" ? "MEGA-PNA (best GNN in the MEGA paper)" : modelName(key)}</th><td className="numeric">{meanAndStd(value.f1_mean, value.f1_std)}</td>
                <td>{publishedLink(key) ? <a href={publishedLink(key)}>{value.source}</a> : value.source}</td>
              </tr>
            ))}</tbody>
          </Table>
        ) : <Status>{result.ok ? "No published benchmarks are recorded." : "Published benchmarks are unavailable while the API is offline."}</Status>}
      </section>
      <section className="glow-panel light-cobalt panel" aria-labelledby="limits">
        <h2 id="limits">Limitations</h2>
        <div className="prose">
          <p>AMLworld is synthetic. Results here cover HI-Small only, and performance on real transactions or other AMLworld subsets remains unmeasured in this evaluation.</p>
          <p>The ensemble averages probabilities across eligible MEGA-PNA seeds. Its test F1 is reported separately from the mean and standard deviation of the single-seed test scores.</p>
        </div>
      </section>
    </>
  );
}
