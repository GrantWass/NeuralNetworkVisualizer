export type FaqItem = {
  question: string;
  answer: string;
};

export function FaqSection({
  title,
  items,
  id = "faq",
}: {
  title: string;
  items: readonly FaqItem[];
  id?: string;
}) {
  return (
    <section aria-labelledby={id} className="mt-10 space-y-4 border-t border-border pt-6">
      <h2 id={id} className="text-xl font-semibold">
        {title}
      </h2>
      <div className="space-y-4">
        {items.map((item) => (
          <div key={item.question}>
            <h3 className="text-base font-semibold text-foreground">
              {item.question}
            </h3>
            <p className="mt-1 max-w-3xl text-sm leading-relaxed text-muted-foreground">
              {item.answer}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}
