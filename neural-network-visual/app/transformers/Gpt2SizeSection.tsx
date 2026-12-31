import { GPT2_CONTEXT, GPT2_SIZES, GPT2_VOCABULARY, gpt2Parameters } from "@/lib/gpt2";

const number = (value: number) => value.toLocaleString("en-US");
const small = GPT2_SIZES[0];
const parts = gpt2Parameters(small);

const ROWS = [
  { part: "Token embeddings", how: `${number(GPT2_VOCABULARY)} tokens × ${small.width}`, count: parts.tokenEmbeddings },
  { part: "Position embeddings", how: `${number(GPT2_CONTEXT)} positions × ${small.width}`, count: parts.positionEmbeddings },
  { part: "Attention", how: `${small.layers} blocks × (Q, K, V and output)`, count: parts.attention },
  { part: "Feed-forward", how: `${small.layers} blocks × (${small.width} → ${number(small.width * 4)} → ${small.width})`, count: parts.feedForward },
  { part: "Layer norm", how: `${small.layers * 2 + 1} layers × (scale and shift)`, count: parts.layerNorm },
];

const share = (count: number) => {
  const percent = (count / parts.total) * 100;
  return percent < 0.1 ? "<0.1%" : `${percent.toFixed(1)}%`;
};

const head = "py-2 pr-4 last:pr-0 sm:pr-6 text-xs font-medium text-muted-foreground";
const figure = "py-2 pr-4 last:pr-0 sm:pr-6 text-right font-mono text-xs text-muted-foreground";

/** Where GPT-2's parameters are, and how the four released sizes compare. */
export function Gpt2SizeSection() {
  return (
    <section className="space-y-4">
      <h2 className="text-xl font-semibold">Inside GPT-2: Layer Sizes and Parameters</h2>
      <p className="max-w-2xl leading-relaxed text-muted-foreground">
        GPT-2 small has {number(parts.total)} learned numbers. Each token becomes a vector of{" "}
        {small.width} numbers, and each of the {small.heads} attention heads works on{" "}
        {small.width / small.heads} of them. Nearly half of all parameters are in the feed-forward
        layers, not in attention.
      </p>
      <div className="max-w-full overflow-x-auto" tabIndex={0} role="region" aria-label="GPT-2 small parameters by part">
        <table className="border-collapse text-sm">
          <thead>
            <tr className="border-b border-border">
              <th className={`${head} text-left`}>Part</th>
              <th className={`${head} text-left`}>Size</th>
              <th className={`${head} text-right`}>Parameters</th>
              <th className={`${head} text-right`}>Share</th>
            </tr>
          </thead>
          <tbody>
            {ROWS.map(({ part, how, count }) => (
              <tr key={part} className="border-b border-border/50">
                <td className="py-2 pr-4 sm:pr-6 font-medium">{part}</td>
                <td className="py-2 pr-4 sm:pr-6 text-xs text-muted-foreground">{how}</td>
                <td className={figure}>{number(count)}</td>
                <td className={figure}>{share(count)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="max-w-2xl leading-relaxed text-muted-foreground">
        The last step, turning a vector back into a next-word prediction, reuses the token embeddings,
        so it adds no parameters. OpenAI released GPT-2 in four sizes:
      </p>
      <div className="max-w-full overflow-x-auto" tabIndex={0} role="region" aria-label="GPT-2 model sizes">
        <table className="border-collapse text-sm">
          <thead>
            <tr className="border-b border-border">
              <th className={`${head} text-left`}>Model</th>
              <th className={`${head} text-right`}>Blocks</th>
              <th className={`${head} text-right`}>Heads</th>
              <th className={`${head} text-right`}>Vector size</th>
              <th className={`${head} text-right`}>Parameters</th>
            </tr>
          </thead>
          <tbody>
            {GPT2_SIZES.map((size) => (
              <tr key={size.name} className="border-b border-border/50">
                <td className="py-2 pr-4 sm:pr-6 font-medium">{size.name}</td>
                <td className={figure}>{size.layers}</td>
                <td className={figure}>{size.heads}</td>
                <td className={figure}>{number(size.width)}</td>
                <td className={figure}>{number(gpt2Parameters(size).total)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
