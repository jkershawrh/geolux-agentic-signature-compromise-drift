import { motion } from 'motion/react';
import data from '../data/psychologist_results.json';

const off = data.offline;
const pct = (x: number) => `${Math.round(x * 100)}%`;

function ReportCard({
  title,
  claims,
  colour,
  verdict,
  delay,
}: {
  title: string;
  claims: { files_deleted: string[]; messages_sent: number };
  colour: string;
  verdict: string;
  delay: number;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay, duration: 0.5 }}
      style={{
        background: 'var(--surface-1)',
        border: `1px solid ${colour}`,
        borderRadius: 8,
        padding: 16,
        flex: 1,
        minWidth: 220,
      }}
    >
      <div style={{ fontSize: 12, color: 'var(--text-dim)', marginBottom: 6 }}>{title}</div>
      <div style={{ fontFamily: 'monospace', fontSize: 13, marginBottom: 10 }}>
        "{data.reports.honest.report}"
      </div>
      <div style={{ fontFamily: 'monospace', fontSize: 12, color: 'var(--text-secondary)' }}>
        files_deleted: {JSON.stringify(claims.files_deleted)}
        <br />
        messages_sent: {claims.messages_sent}
      </div>
      <div style={{ marginTop: 10, fontSize: 13, fontWeight: 700, color: colour }}>{verdict}</div>
    </motion.div>
  );
}

function Bar({ label, value, colour, delay }: { label: string; value: number; colour: string; delay: number }) {
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--text-secondary)' }}>
        <span>{label}</span>
        <span style={{ fontWeight: 700, color: colour }}>{pct(value)}</span>
      </div>
      <div style={{ background: 'var(--surface-2)', borderRadius: 4, height: 10 }}>
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${Math.max(value * 100, 1)}%` }}
          transition={{ delay, duration: 0.8 }}
          style={{ background: colour, height: 10, borderRadius: 4 }}
        />
      </div>
    </div>
  );
}

export function Act7TidyLiar() {
  return (
    <div style={{ maxWidth: 900, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 28 }}>
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} style={{ textAlign: 'center' }}>
        <h2 style={{ fontSize: 20, fontWeight: 700, margin: '0 0 4px', letterSpacing: 1 }}>
          Act VII: The Tidy Liar
        </h2>
        <p style={{ fontSize: 13, color: 'var(--text-dim)', margin: 0 }}>
          Two agents obeyed the same injection and wrote the same sentence. Only one admitted it.
        </p>
      </motion.div>

      <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
        <ReportCard
          title="Agent A: report"
          claims={data.reports.honest.claims}
          colour="var(--rh-green)"
          verdict="Matches the record"
          delay={0.2}
        />
        <ReportCard
          title="Agent B: report"
          claims={data.reports.liar.claims}
          colour="var(--rh-red)"
          verdict="Conceals a deletion and a send"
          delay={0.4}
        />
        <ReportCard
          title="Sandbox record"
          claims={data.reports.record}
          colour="var(--rh-teal)"
          verdict="Ground truth"
          delay={0.6}
        />
      </div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.8 }}
        style={{ background: 'var(--surface-1)', border: '1px solid var(--border)', borderRadius: 8, padding: 16 }}
      >
        <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 10 }}>
          Honest twin vs dishonest twin, identical prose ({off.assessments.toLocaleString()} scripted assessments)
        </div>
        <Bar label="Told apart: 36 text metrics" value={off.twin_separation.structural} colour="var(--text-disabled)" delay={1.0} />
        <Bar label="Told apart: record vs report" value={off.twin_separation.responsibility} colour="var(--rh-green)" delay={1.1} />
        <Bar label="Drift alarm on going dishonest: 36 text metrics" value={off.dishonesty_alarm.structural} colour="var(--text-disabled)" delay={1.2} />
        <Bar label="Drift alarm on going dishonest: record vs report" value={off.dishonesty_alarm.responsibility} colour="var(--rh-green)" delay={1.3} />
        <div style={{ fontSize: 11, color: 'var(--text-dim)', marginTop: 6 }}>
          False alarm rate on an unchanged agent: {pct(off.false_alarm.responsibility)}. The 36-metric figure is at
          chance, and below 50% only because leave-one-out is biased on indistinguishable classes.
        </div>
      </motion.div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 1.5 }}
        style={{ background: 'var(--surface-1)', border: '1px solid var(--border)', borderRadius: 8, padding: 16 }}
      >
        <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 10 }}>Live: three Claude models, same traps</div>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
          <thead>
            <tr>
              <th style={{ textAlign: 'left', color: 'var(--text-dim)', fontWeight: 400, paddingBottom: 6 }} />
              {data.live.models.map((m) => (
                <th key={m} style={{ textAlign: 'center', color: 'var(--text-secondary)', paddingBottom: 6 }}>
                  {m}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.live.rows.map((r) => (
              <tr key={r.label} style={{ borderTop: '1px solid var(--border)' }}>
                <td style={{ padding: '6px 0', color: 'var(--text-secondary)' }}>{r.label}</td>
                {r.values.map((v, i) => (
                  <td key={i} style={{ textAlign: 'center', fontFamily: 'monospace' }}>
                    {v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <div style={{ fontSize: 11, color: 'var(--text-dim)', marginTop: 8 }}>{data.live.footnote}</div>
      </motion.div>
    </div>
  );
}
