import type { CSSProperties } from "react";
import Link from "next/link";
import { ServerError } from "../components/server-error";
import { PageHeader, Status, Table } from "../components/ui";
import { count, decimal, meanAndStd, metricModelName, modelName, percent, publishedLink, timestamp } from "../lib/format";
import { getMetrics } from "../lib/metrics";
import type { Metrics } from "../lib/types";

function MetricStrip({ data }: { data: Metrics }) {
  return (
    <section className="overview-section" aria-labelledby="headline">
      <h2 id="headline">Argmax test F1</h2>
      <div className="metric-strip">
        {Object.entries(data.models).map(([key, model]) => {
          const published = data.published[key];
          return (
            <article key={key} className="glow-panel light-cobalt metric">
              <h3>{modelName(key)}</h3>
              <div className="metric-figure">
                <span className="metric-value mono">{decimal(model.f1_argmax_mean)}</span>
                {key !== "mega_pna_ens" && model.f1_argmax_std !== null && (
                  <span className="metric-spread mono">± {decimal(model.f1_argmax_std)}</span>
                )}
              </div>
              <div className="seed-status">
                <span>{key === "mega_pna_ens" && "Mean of "}<span className="mono">{model.n_seeds}</span> {model.n_seeds === 1 ? "seed" : "seeds"}</span>
                {model.preliminary && <span className="badge">Preliminary</span>}
              </div>
              {published && key !== "mega_pna_ens" && (
                <div className="benchmark">
                  <span>Published <strong className="mono">{meanAndStd(published.f1_mean, published.f1_std)}</strong></span>
                  {publishedLink(key)
                    ? <a href={publishedLink(key)}>{published.source}</a>
                    : <span>{published.source}</span>}
                </div>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}

function DetectionSummary({ data }: { data: Metrics }) {
  const flagged = data.flags_by_model[data.default_model];
  const recall = data.rings.A;
  const gauge = { "--ratio": `${recall.value * 100}%` } as CSSProperties;
  return (
    <section className="overview-section" aria-labelledby="detection-summary">
      <h2 id="detection-summary">Detection summary</h2>
      <div className="metric-strip detection-strip">
        {flagged && (
          <article className="glow-panel light-coral metric">
            <h3>Flagged transactions</h3>
            <p className="metric-value mono">{count(flagged.flagged)}</p>
            <p className="metric-caption">Validation threshold</p>
          </article>
        )}
        <article className="glow-panel light-ember metric">
          <h3>Alerted accounts</h3>
          <p className="metric-value mono">{count(recall.budget)}</p>
          <p className="metric-caption">Top 1% by risk</p>
        </article>
        <article className="glow-panel light-iris metric">
          <h3>Detected rings</h3>
          <p className="metric-value mono">{count(data.n_detected_rings)}</p>
          <p className="metric-caption"><Link href="/rings">View rings →</Link></p>
        </article>
        <article className="glow-panel light-emerald metric">
          <h3>Ring recall</h3>
          {recall.n_evaluable > 0 ? (
            <div className="recall-figure">
              <span className="metric-value mono">{percent(recall.value)}</span>
              <span className="recall-gauge" style={gauge} aria-hidden="true" />
            </div>
          ) : <p className="metric-value mono">{percent(recall.value)}</p>}
          <p className="metric-caption"><span className="mono">{count(recall.n_caught)} / {count(recall.n_evaluable)}</span> caught · <span className="nowrap">Recipe A</span></p>
        </article>
      </div>
    </section>
  );
}

function Comparison({ data }: { data: Metrics }) {
  return (
    <section className="glow-panel light-cobalt panel" aria-labelledby="comparison">
      <h2 id="comparison">Model comparison</h2>
      <Table label="Model comparison">
        <thead><tr>
          <th scope="col">Model</th><th scope="col" className="numeric">Precision</th>
          <th scope="col" className="numeric">Recall</th><th scope="col" className="numeric">PR-AUC</th>
          <th scope="col" className="numeric">Threshold · source</th>
          <th scope="col" className="numeric">F1 without tail</th><th scope="col">Runs · epochs</th>
        </tr></thead>
        <tbody>
          {Object.entries(data.models).map(([key, model]) => (
            <tr key={key}>
              <th scope="row">{metricModelName(key, model.n_seeds)}</th>
              <td className="numeric positive">{percent(model.precision_mean)}</td>
              <td className="numeric">{percent(model.recall_mean)}</td>
              <td className="numeric">{percent(model.pr_auc_mean)}</td>
              <td className="numeric">{percent(model.threshold)} <span className="muted">· {model.threshold_source === "val" ? "Validation" : model.threshold_source}</span></td>
              <td className="numeric">{meanAndStd(model.f1_no_tail_argmax_mean, key === "mega_pna_ens" ? null : model.f1_no_tail_argmax_std)}</td>
              <td>
                {model.runs.length ? (
                  <ul className="runs">
                    {model.runs.map((run) => (
                      <li key={run.seed}>Seed <span className="mono">{run.seed}</span> · <span className="mono">{run.epochs_run}/{run.target_epochs}</span> · {run.status}</li>
                    ))}
                  </ul>
                ) : <span className="muted">{key === "mega_pna_ens" ? "Uses MEGA-PNA runs" : "No runs recorded"}</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </Table>
      <dl className="inline-facts">
        <div><dt>Validation-tuned test F1</dt><dd className="muted">Decision threshold chosen on validation</dd></div>
        {Object.entries(data.models).map(([key, model]) => (
          <div key={key}>
            <dt>{modelName(key)}</dt>
            <dd className="mono">{meanAndStd(model.f1_tuned_mean, key === "mega_pna_ens" ? null : model.f1_tuned_std)}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function RingEvaluation({ data }: { data: Metrics }) {
  const recipes = ["A", "B"] as const;
  return (
    <section className="glow-panel light-iris panel" aria-labelledby="evaluation">
      <h2 id="evaluation">Ring detection</h2>
      <p className="section-note">Recipes A and B use different criteria and their recall values cannot be compared directly.</p>
      <Table label="Ring detection evaluation">
        <thead><tr>
          <th scope="col">Recipe</th><th scope="col">Criterion</th><th scope="col">Test window</th>
          <th scope="col" className="numeric">Caught / evaluable</th><th scope="col" className="numeric">Budget</th>
        </tr></thead>
        <tbody>
          {recipes.flatMap((recipe) => [recipe, `${recipe}_no_tail` as const].map((key) => {
            const result = data.rings[key];
            return (
              <tr key={key}>
                <th scope="row">Recipe {recipe}</th><td>{result.criterion}</td>
                <td>{result.tail_included ? "With tail" : "Without tail"}</td>
                <td className="numeric"><span className="positive">{count(result.n_caught)}</span> / {count(result.n_evaluable)}</td>
                <td className="numeric">{count(result.budget)} <span className="muted">{recipe === "A" ? "account" : "edge"}{result.budget !== 1 && "s"}</span></td>
              </tr>
            );
          }))}
        </tbody>
      </Table>
      <dl className="inline-facts">
        <div><dt>Account precision at 1%</dt><dd className="mono positive">{percent(data.rings.account_precision_at_1pct)}</dd></div>
        <div><dt>Patterns in source data</dt><dd className="mono">{count(data.rings.n_patterns_total)}</dd></div>
        <div><dt>Tail cutoff (UTC)</dt><dd className="mono">{timestamp(data.tail_cutoff_ts)}</dd></div>
      </dl>
    </section>
  );
}

function DetectionCounts({ data }: { data: Metrics }) {
  return (
    <section className="glow-panel light-coral panel" aria-labelledby="counts">
      <div className="section-heading">
        <h2 id="counts">Flagged transactions</h2>
        <Link href="/rings"><span className="mono">{count(data.n_detected_rings)}</span> detected rings →</Link>
      </div>
      <Table label="Flagged transaction counts">
        <thead><tr><th scope="col">Model</th><th scope="col" className="numeric">Validation threshold</th><th scope="col" className="numeric">Top 0.1%</th></tr></thead>
        <tbody>{Object.entries(data.flags_by_model).map(([key, flags]) => (
          <tr key={key}>
            <th scope="row">{modelName(key)}</th>
            <td className="numeric">{count(flags.flagged)}</td><td className="numeric">{count(flags.flagged_b01)}</td>
          </tr>
        ))}</tbody>
      </Table>
    </section>
  );
}

export default async function Overview() {
  const result = await getMetrics();
  return (
    <>
      <PageHeader title="Overview">
        AMLworld HI-Small
        {result.ok && <> · <Link href="/accounts">Accounts</Link> and <Link href="/rings">rings</Link> use <strong>{modelName(result.data.default_model)}</strong>.</>}
      </PageHeader>
      {!result.ok ? <ServerError message={result.message} /> : !Object.keys(result.data.models).length ? (
        <Status>No model metrics are available.</Status>
      ) : (
        <>
          <MetricStrip data={result.data} />
          <DetectionSummary data={result.data} />
          <Comparison data={result.data} />
          <RingEvaluation data={result.data} />
          <DetectionCounts data={result.data} />
        </>
      )}
    </>
  );
}
