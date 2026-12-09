import type { Metadata } from "next";
import { ServerError } from "../../components/server-error";
import { PageHeader, Status, Table } from "../../components/ui";
import { count, meanAndStd, metricModelName, modelName, publishedLink } from "../../lib/format";
import { getMetrics } from "../../lib/metrics";

export const metadata: Metadata = { title: "Model card" };

export default async function ModelCard() {
  const result = await getMetrics();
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
          <dl className="inline-facts">
            {models.map(([key, model]) => (
              <div key={key}>
                <dt>{metricModelName(key, model.n_seeds)}</dt>
                <dd><span className="mono">{count(model.n_seeds)}</span> {model.n_seeds === 1 ? "seed" : "seeds"}{model.preliminary && " · Preliminary"}</dd>
              </div>
            ))}
          </dl>
        ) : <Status>No training runs are available.</Status>}
      </section>
      <section className="glow-panel light-cobalt panel" aria-labelledby="benchmark">
        <h2 id="benchmark">Published comparison</h2>
        {published.length ? (
          <Table label="Published comparison">
            <thead><tr><th scope="col">Model</th><th scope="col" className="numeric">HI-Small F1 (%)</th><th scope="col">Source</th></tr></thead>
            <tbody>{published.map(([key, value]) => (
              <tr key={key}>
                <th scope="row">{modelName(key)}</th><td className="numeric">{meanAndStd(value.f1_mean, value.f1_std)}</td>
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
