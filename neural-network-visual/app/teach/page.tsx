import type { Metadata } from "next";
import Link from "next/link";
import { JsonLd } from "@/components/JsonLd";
import { CopyLinkButton } from "@/components/CopyLinkButton";
import { setupPath } from "@/components/network/lib/setupLink";
import { EXERCISES } from "./exercises";

const TITLE = "Neural Network Lesson Plan: Free Interactive Exercises";
const DESCRIPTION =
  "A free 45-minute neural network lesson plan. Four hands-on exercises on activation functions, learning rate, vanishing gradients and overfitting. No signup.";
const URL = "https://www.nn-visual.com/teach";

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
  learningResourceType: "Lesson plan",
  educationalLevel: "Undergraduate",
  timeRequired: "PT45M",
  teaches: EXERCISES.map((exercise) => exercise.title),
  audience: { "@type": "EducationalAudience", educationalRole: "teacher" },
  isAccessibleForFree: true,
  inLanguage: "en",
  author: { "@type": "Person", name: "Grant Wasserman", url: "https://grantwasserman.com" },
};

const linkClass = "underline underline-offset-4 hover:text-foreground";

export default function TeachPage() {
  return (
    <div className="mx-auto max-w-6xl p-4">
      <JsonLd data={learningResourceLd} />

      <header className="mb-6 mt-4 space-y-4 border-b border-border pb-6">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-widest text-indigo-600 dark:text-indigo-400">
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-indigo-500" />
          For teachers
        </span>
        <h1 className="text-3xl font-bold tracking-tight">Neural Network Lesson Plan</h1>
        <p className="max-w-2xl leading-relaxed text-muted-foreground">
          Four exercises for a 45-minute class. Each link opens the{" "}
          <Link href="/" className={linkClass}>
            neural network simulator
          </Link>{" "}
          with the network already set up, so students only press Initialize and Train.
        </p>
        <div className="flex flex-wrap items-center gap-3">
          <Link
            href="/teach/worksheet"
            className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700"
          >
            Student worksheet
          </Link>
          <CopyLinkButton path="/teach" label="Copy link to this lesson" />
        </div>
      </header>

      <ol className="space-y-6">
        {EXERCISES.map((exercise, index) => (
          <li key={exercise.title} className="space-y-4 rounded-xl border border-border bg-card p-4 sm:p-6">
            <div className="space-y-1">
              <p className="text-xs font-medium text-muted-foreground">
                Exercise {index + 1} · {exercise.minutes} minutes
              </p>
              <h2 className="text-xl font-semibold">{exercise.title}</h2>
              <p className="max-w-3xl leading-relaxed text-muted-foreground">{exercise.question}</p>
            </div>

            <ul className="grid gap-3 sm:grid-cols-2">
              {exercise.setups.map(({ label, setup }) => (
                <li
                  key={label}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-muted/40 px-3 py-2"
                >
                  <a
                    href={setupPath(setup)}
                    target="_blank"
                    rel="noopener"
                    className="text-sm font-semibold text-indigo-600 underline underline-offset-4 hover:text-indigo-800 dark:text-indigo-400 dark:hover:text-indigo-300"
                  >
                    {label}
                    <span className="sr-only"> (opens the simulator in a new tab)</span>
                  </a>
                  <CopyLinkButton path={setupPath(setup)} />
                </li>
              ))}
            </ul>

            <dl className="grid gap-4 text-sm leading-relaxed text-muted-foreground md:grid-cols-3">
              <div>
                <dt className="font-semibold text-foreground">What to do</dt>
                <dd>{exercise.steps}</dd>
              </div>
              <div>
                <dt className="font-semibold text-foreground">What you should see</dt>
                <dd>{exercise.expect}</dd>
              </div>
              <div>
                <dt className="font-semibold text-foreground">Why it happens</dt>
                <dd>{exercise.why}</dd>
              </div>
            </dl>
          </li>
        ))}
      </ol>

      <section className="mt-10 space-y-3">
        <h2 className="text-xl font-semibold">Before Class</h2>
        <ul className="max-w-3xl list-disc space-y-1 pl-5 leading-relaxed text-muted-foreground">
          <li>
            Give students the{" "}
            <Link href="/teach/worksheet" className={linkClass}>
              worksheet
            </Link>
            . It has the same links and prints cleanly. The answers are only on this page.
          </li>
          <li>Phones, tablets and laptops all work. Students need an internet connection but no account.</li>
          <li>Weights start out random, so results vary. If a run gets stuck, initialize again.</li>
          <li>A trained network is kept for three hours, then has to be initialized again.</li>
        </ul>
      </section>

      <section className="mt-10 space-y-3">
        <h2 className="text-xl font-semibold">Make Your Own Exercise</h2>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          Set up any network in the{" "}
          <Link href="/" className={linkClass}>
            simulator
          </Link>{" "}
          and choose “Copy link to this setup”. The link saves the dataset, layers, activation
          functions, learning rate and epochs per click, and works in a slide or course page.
        </p>
      </section>

      <section className="mt-10 space-y-3 border-t border-border pt-6">
        <h2 className="text-xl font-semibold">More for Your Course</h2>
        <ul className="max-w-3xl list-disc space-y-1 pl-5 leading-relaxed text-muted-foreground">
          <li>
            <Link href="/diagram" className={linkClass}>
              Neural network diagram
            </Link>
            : a labeled picture to download for slides
          </li>
          <li>
            <Link href="/cnn" className={linkClass}>
              CNN visualization
            </Link>
            : convolution, ReLU and pooling, one step at a time
          </li>
          <li>
            <Link href="/attention" className={linkClass}>
              Self-attention visualization
            </Link>{" "}
            and{" "}
            <Link href="/transformers" className={linkClass}>
              transformer visualization
            </Link>
            : how language models work
          </li>
        </ul>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          Using this in a course?{" "}
          <Link href="/about#contact" className={linkClass}>
            Tell me how it went
          </Link>
          .
        </p>
      </section>
    </div>
  );
}
