export function Pagination({
  page, size, hasNext, previous, next, label = "Table pagination",
}: {
  page: number; size?: number; hasNext: boolean; previous: () => void; next: () => void; label?: string;
}) {
  return (
    <nav className="pagination" aria-label={label}>
      <div role="status">
        Page <span className="mono">{page}</span>
        {size !== undefined && <span className="muted"> · <span className="mono">{size}</span> {size === 1 ? "record" : "records"}</span>}
      </div>
      <div className="button-group">
        <button type="button" disabled={page <= 1} onClick={previous}>Previous</button>
        <button type="button" disabled={!hasNext} onClick={next}>Next</button>
      </div>
    </nav>
  );
}
