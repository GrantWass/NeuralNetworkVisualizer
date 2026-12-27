import type { Metadata } from "next";
import { JsonLd } from "@/components/JsonLd";
import { CopyLinkButton } from "@/components/CopyLinkButton";
import { PrintButton } from "@/components/PrintButton";
import { setupPath } from "@/components/network/lib/setupLink";
import { EXERCISES } from "../exercises";

const TITLE = "Neural Network Worksheet: Free Printable for Students";
const DESCRIPTION =
  "A free printable neural network worksheet. Predict, train and explain: four hands-on exercises students complete with an online neural network simulator.";
const URL = "https://www.nn-visual.com/teach/worksheet";

export const metadata: Metadata = {
  title: { absolute: TITLE },
  description: DESCRIPTION,
  alternates: { canonical: URL },
  openGraph: { title: TITLE, description: DESCRIPTION, url: URL },
};

const learningResourceLd = {
  "@context": "https://schema.org",
  "@type": "LearningResource",
  name: TITLE,
  description: DESCRIPTION,
  url: URL,
  learningResourceType: "Worksheet",
  educationalLevel: "Undergraduate",
  timeRequired: "PT45M",
  isPartOf: { "@type": "LearningResource", url: "https://www.nn-visual.com/teach" },
  audience: { "@type": "EducationalAudience", educationalRole: "student" },
  isAccessibleForFree: true,
  inLanguage: "en",
  author: { "@type": "Person", name: "Grant Wasserman", url: "https://grantwasserman.com" },
};

function BlankLines({ count }: { count: number }) {
  return (
    <div aria-hidden="true">
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="h-8 border-b border-gray-400 print:h-6" />
      ))}
    </div>
  );
}

// The answers live on /teach. Nothing from an exercise's `expect` or `why` belongs here.
export default function WorksheetPage() {
  return (
    <div className="mx-auto max-w-3xl p-4 print:max-w-none print:p-0">
      <JsonLd data={learningResourceLd} />

      <header className="mb-6 mt-4 space-y-4 border-b border-border pb-6 print:mb-4 print:mt-0 print:pb-4">
        <h1 className="text-3xl font-bold tracking-tight print:text-2xl">Neural Network Worksheet</h1>
        <p className="leading-relaxed text-muted-foreground print:text-sm print:text-black">
          For each exercise, write your prediction first. Then open each network, press Initialize
          and Train, and record what happens.
        </p>
        <div className="flex flex-wrap items-center gap-3 print:hidden">
          <PrintButton />
          <CopyLinkButton path="/teach/worksheet" label="Copy link for students" />
        </div>
        <p className="hidden text-sm print:block">Open the networks from nn-visual.com/teach/worksheet</p>
        <div className="hidden gap-8 pt-2 text-sm print:flex">
          <span className="flex-1 border-b border-gray-400 pb-1">Name</span>
          <span className="w-48 border-b border-gray-400 pb-1">Date</span>
        </div>
      </header>

      <ol className="space-y-10 print:space-y-5">
        {EXERCISES.map((exercise, index) => (
          <li key={exercise.title} className="space-y-4 break-inside-avoid print:space-y-2 print:text-sm">
            <h2 className="text-xl font-semibold print:text-base">
              {index + 1}. {exercise.question}
            </h2>
            <div>
              <p className="font-medium">My prediction</p>
              <BlankLines count={1} />
            </div>
            <p className="leading-relaxed text-muted-foreground print:text-black">{exercise.steps}</p>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead>
                  <tr>
                    {["Network", ...exercise.record].map((heading) => (
                      <th key={heading} scope="col" className="border border-gray-400 px-2 py-1.5 font-medium print:py-1">
                        {heading}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {exercise.setups.map(({ label, setup }) => (
                    <tr key={label}>
                      <th scope="row" className="border border-gray-400 px-2 py-2.5 print:py-1.5 font-medium">
                        <a
                          href={setupPath(setup)}
                          target="_blank"
                          rel="noopener"
                          className="text-indigo-600 underline underline-offset-4 hover:text-indigo-800 dark:text-indigo-400 print:text-black print:no-underline"
                        >
                          {label}
                          <span className="sr-only"> (opens the simulator in a new tab)</span>
                        </a>
                      </th>
                      {exercise.record.map((heading) => (
                        <td key={heading} className="border border-gray-400 px-2 py-2.5 print:py-1.5" />
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div>
              <p className="font-medium">{exercise.explain}</p>
              <BlankLines count={3} />
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
