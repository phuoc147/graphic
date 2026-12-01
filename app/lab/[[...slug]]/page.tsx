import Link from "next/link";
import { notFound } from "next/navigation";

const modules = import.meta.glob<{ default: React.ComponentType }>("/routers/**/*.tsx");

const registry: Record<string, () => Promise<{ default: React.ComponentType }>> = Object.fromEntries(
  Object.entries(modules).map(([key, load]) => [key.replace(/^\/routers\//, "").replace(/\.tsx$/, ""), load]),
);

export function generateStaticParams() {
  return [{ slug: undefined }, ...Object.keys(registry).map((s) => ({ slug: s.split("/") }))];
}

export default async function LabPage({ params }: PageProps<"/lab/[[...slug]]">) {
  const { slug } = await params;

  if (!slug) {
    return (
      <main className="p-6">
        <h1 className="mb-4 text-xl font-semibold">Lab</h1>
        <ul className="list-disc pl-6">
          {Object.keys(registry).map((s) => (
            <li key={s}>
              <Link href={`/lab/${s}`} className="underline">
                {s}
              </Link>
            </li>
          ))}
        </ul>
      </main>
    );
  }

  const load = registry[slug.join("/")];
  if (!load) notFound();
  const { default: Page } = await load();
  return <Page />;
}
