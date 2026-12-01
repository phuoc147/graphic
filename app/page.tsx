"use client";

import { create_graphic, setup_default } from "@/core/setup";
import { createCube, create_mesh } from "@/core/graphic_object";
import { useEffect, useRef } from "react";

export default function Home() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {

    async function initCanvas(canvas: HTMLCanvasElement) {
      const { scene, programs } = await create_graphic(canvas, setup_default);
      const cube = create_mesh(scene.engine.global_ctx, createCube());
      scene.engine.add_object(cube, programs.meshes);
    }

    const canvas = canvasRef.current!;
    initCanvas(canvas);

    return () => {
      // Cleanup logic if needed
    }
  }, []);

  return (
    <div className="w-full h-full flex flex-col">
      <div className="bg-gray-800 text-white p-4">header</div>

      <div className="relative w-full h-full overflow-hidden">
        <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />

        <div className="absolute right-0 z-10 h-full w-80 bg-gray-400 shadow-xl">
          Right Panel
        </div>
      </div>
    </div>
  );
}
