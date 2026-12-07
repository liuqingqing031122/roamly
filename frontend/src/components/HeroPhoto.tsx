import { useState, type ReactNode } from "react";

/**
 * The homepage photograph, served from `frontend/public/images/` in two sizes.
 *
 * The author's own photo of a Swiss alpine village (metadata removed). Any other photo
 * must have a licence that allows this use.
 */
export const HERO_PHOTO = {
  src: "/images/hero.jpg", // 1280 × 800
  srcSet: "/images/hero.jpg 1280w, /images/hero-2400.jpg 2400w",
  alt: "Wooden chalets with red shutters on green meadows in a Swiss alpine valley",
};

/**
 * The photo fixed behind the whole homepage: the hero shows it clearly, and the form
 * section slides over it with a forest tint and a frosted-glass card. If the image
 * cannot load, the layer stays plain forest green so all text remains readable.
 */
export function PhotoBackdrop() {
  const [failed, setFailed] = useState(false);

  return (
    <div aria-hidden="true" className="fixed inset-0 -z-10 bg-forest">
      {!failed && (
        <img
          src={HERO_PHOTO.src}
          srcSet={HERO_PHOTO.srcSet}
          sizes="100vw"
          alt=""
          onError={() => setFailed(true)}
          fetchPriority="high"
          className="size-full object-cover object-[center_55%] brightness-[0.97] saturate-[1.08]"
        />
      )}
    </div>
  );
}

/** The first viewport over the photo, with content centred on it. */
export function PhotoHero({ children }: { children: ReactNode }) {
  return (
    <section className="relative isolate flex min-h-svh items-center justify-center overflow-hidden">
      {/* The backdrop is decorative to assistive technology; describe it once here. */}
      <span className="sr-only">{HERO_PHOTO.alt}</span>
      {/* A light, even veil keeps the photo calm; it is deeper only where text sits
          (the header band and a soft pool behind the title). */}
      <div
        aria-hidden="true"
        className="absolute inset-0 -z-10 bg-[linear-gradient(to_bottom,rgb(16_28_22/0.38),rgb(16_28_22/0.1)_18%),radial-gradient(ellipse_52%_34%_at_50%_47%,rgb(16_28_22/0.5),rgb(16_28_22/0.18)_60%,transparent_85%)]"
      />
      {/* The photo deepens into the tint of the form section, with no hard edge. */}
      <div
        aria-hidden="true"
        className="absolute inset-x-0 bottom-0 -z-10 h-[30%] bg-[linear-gradient(to_bottom,transparent,var(--color-forest-tint))]"
      />
      {children}
    </section>
  );
}
