import type { Metadata } from "next";
import { JsonLd } from "@/components/JsonLd";
import AttentionVizClient from "./AttentionVizClient";

const TITLE = "Self-Attention Visualization: Interactive BERT Heatmaps";
const DESCRIPTION =
  "See how self-attention works with real BERT attention weights. Explore tokens, query-key scores, attention heads, and encoder vs. decoder masking.";

export const metadata: Metadata = {
  title: { absolute: TITLE },
  description: DESCRIPTION,
  alternates: { canonical: "https://www.nn-visual.com/attention" },
  openGraph: {
    title: TITLE,
    description: DESCRIPTION,
    url: "https://www.nn-visual.com/attention",
  },
};

const learningResourceLd = {
  "@context": "https://schema.org",
  "@type": "LearningResource",
  name: "Self-Attention Visualization — Interactive Attention Weights",
  description:
    "Explore self-attention, the mechanism behind every major language model. Click through attention patterns and see how transformers handle pronouns, agreement, and long-range dependencies.",
  url: "https://www.nn-visual.com/attention",
  learningResourceType: "Interactive simulation",
  educationalLevel: "Undergraduate",
  teaches: [
    "Self-attention",
    "Attention visualization",
    "Attention heatmap",
    "Transformers",
    "Multi-head attention",
    "Query Key Value vectors",
    "BERT",
    "Anaphora resolution",
  ],
  audience: {
    "@type": "EducationalAudience",
    educationalRole: "student",
  },
  isAccessibleForFree: true,
  inLanguage: "en",
  author: {
    "@type": "Person",
    name: "Grant Wasserman",
    url: "https://grantwasserman.com",
  },
};

const articleLd = {
  "@context": "https://schema.org",
  "@type": "Article",
  headline: "Self-Attention Visualization: How Attention Works",
  description:
    "A hands-on explanation of self-attention, the core mechanism behind transformer models like GPT, Claude, and BERT, with real BERT attention weights.",
  url: "https://www.nn-visual.com/attention",
  author: {
    "@type": "Person",
    name: "Grant Wasserman",
    url: "https://grantwasserman.com",
  },
  publisher: {
    "@type": "Person",
    name: "Grant Wasserman",
  },
  datePublished: "2026-05-11",
  dateModified: "2026-12-27",
};

export default function AttentionPage() {
  return (
    <>
      <JsonLd data={learningResourceLd} />
      <JsonLd data={articleLd} />
      <AttentionVizClient />
    </>
  );
}
