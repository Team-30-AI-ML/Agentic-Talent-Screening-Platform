import { useNavigate } from "react-router";
import { Trash2, Zap } from "lucide-react";
import { jobApi, jobUrl, useCommand, useJob } from "./api";
import type { ScorePlan } from "./models";
import { actionReason, Button, Chip, Dialog, ErrorNotice, humanize, Notice, plural } from "./ui";

export function DeleteResumeButton({ id, onClick, iconOnly = false }: {
  id: string; onClick: () => void; iconOnly?: boolean;
}) {
  return <Button variant="danger" className={iconOnly ? "icon-button" : undefined}
    aria-label={`Delete resume ${id}`} title="Delete resume" onClick={onClick}>
    <Trash2 size={16} />{!iconOnly && "Delete resume"}
  </Button>;
}

export function DeleteResumes({ candidateIds, onClose, onDeleted }: {
  candidateIds: string[]; onClose: () => void; onDeleted: () => void;
}) {
  const job = useJob();
  const command = useCommand(job.job_id);
  return <Dialog title={`Delete ${plural(candidateIds.length, "resume")}?`}
    description="This action cannot be undone." onClose={onClose} busy={command.pending}>
    <div className="stack">
      <p>Remove the selected resumes, evidence, and scores from <strong>{job.role_title}</strong>.
        Affected rankings and shortlists keep only their remaining records.</p>
      <p>Deletion stops any affected scoring run. If it changes the current ranking, use Re-Rank to update the remaining pool.</p>
      {candidateIds.length <= 5 && <p className="small muted code-text">{candidateIds.join(", ")}</p>}
      <ErrorNotice error={command.error} />
      <div className="dialog-actions">
        <Button variant="secondary" disabled={command.pending} onClick={onClose}>Cancel</Button>
        <Button variant="danger" busy={command.pending} onClick={async () => {
          const path = `${jobApi(job.job_id)}/candidates`;
          const [first] = candidateIds;
          if (!first) return;
          const result = candidateIds.length === 1
            ? await command.submit<{ deleted_count: number }>("DELETE", `${path}/${encodeURIComponent(first)}`, null)
            : await command.submit<{ deleted_count: number }>("DELETE", path, { candidate_ids: candidateIds });
          if (result) onDeleted();
        }}><Trash2 size={16} /> Delete {candidateIds.length === 1 ? "resume" : "resumes"}</Button>
      </div>
    </div>
  </Dialog>;
}

export function ConfirmScore({ plan, onClose, refresh }: {
  plan: ScorePlan; onClose: () => void; refresh: () => Promise<void>;
}) {
  const job = useJob();
  const navigate = useNavigate();
  const command = useCommand(job.job_id);
  const excluded = Object.entries(plan.excluded_counts).filter(([, count]) => count > 0);
  return <Dialog title={plan.rerank_required ? "Re-rank remaining candidates?" : "Confirm scoring run"}
    description={`Use Requirements v${plan.profile_version} for this pool.`} onClose={onClose} busy={command.pending}>
    <div className="stack">
      <div className="confirmation-context"><span><strong>{plan.role_title}</strong><small>{plural(plan.pool_count, "uploaded resume")}</small></span>
        <Chip tone="blue">{plan.mode === "incremental" ? "Incremental run" : "Full run"}</Chip></div>
      <dl className="review-counts">
        <div><dt>New scores to compute</dt><dd>{plan.to_score_count}</dd></div>
        <div><dt>Previous scores to reuse</dt><dd>{plan.reuse_count}</dd></div>
        {excluded.map(([status, count]) => <div key={status}><dt>Excluded · {humanize(status)}</dt><dd>{count}</dd></div>)}
      </dl>
      <p className="small muted">{plan.rerank_required
        ? "This publishes a new ranking. Review the new shortlist before you approve it."
        : "The run captures ready candidates at confirmation time. The previous ranking remains available while it runs."}</p>
      <ErrorNotice error={command.error} />
      <div className="dialog-actions">
        <Button variant="secondary" onClick={onClose} disabled={command.pending}>Cancel</Button>
        {command.error ? <Button onClick={async () => { await refresh(); command.reset(); }}>Refresh confirmation</Button>
          : <Button busy={command.pending} disabled={!plan.can_start || !plan.plan_token} onClick={async () => {
            if (await command.submit("POST", `${jobApi(job.job_id)}/scoring-runs`, { plan_token: plan.plan_token })) {
              onClose();
              navigate(`${jobUrl(job.job_id)}/rankings`);
            }
          }}><Zap size={16} /> {plan.rerank_required ? "Re-Rank" : "Start scoring"}</Button>}
      </div>
      {!plan.can_start && <Notice tone="amber">{actionReason(plan.reason_code)}</Notice>}
    </div>
  </Dialog>;
}
