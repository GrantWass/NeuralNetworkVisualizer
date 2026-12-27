import type { FaqItem } from "@/components/FaqSection";

export const ATTENTION_FAQS: readonly FaqItem[] = [
  {
    question: "How do I read an attention heatmap?",
    answer:
      "Pick the row for the token whose context you care about, then look across the columns to see which tokens it draws information from. Darker cells are stronger attention weights. Comparing several heads in the same layer shows how different heads track different relationships, such as previous-token links, syntax or coreference.",
  },
  {
    question: "What is the difference between self-attention and cross-attention?",
    answer:
      "Self-attention compares tokens within one sequence, so queries, keys and values all come from the same sentence. Cross-attention lets one sequence, usually the decoder, look at another sequence, usually the encoder output; queries come from the decoder while keys and values come from the encoder.",
  },
];
