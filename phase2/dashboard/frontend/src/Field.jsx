import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

// Procedural illustration, not a geographic map or measured field simulation.
export default function Field({ active = 3, motion = true }) {
  const host = useRef(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const el = host.current;
    let renderer,
      frame = 0,
      observer,
      disposed = false;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: false,
        powerPreference: "low-power",
      });
      renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
      renderer.setClearColor(0x111a14, 0);
      el.appendChild(renderer.domElement);
      renderer.domElement.setAttribute(
        "aria-label",
        "Illustrative 3D crop terrain",
      );
      const scene = new THREE.Scene();
      scene.fog = new THREE.FogExp2(0x101912, 0.033);
      const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 90);
      camera.position.set(10, 10, 13);
      camera.lookAt(0, 0, 0);
      const group = new THREE.Group();
      group.rotation.y = -0.25;
      scene.add(group);
      scene.add(new THREE.AmbientLight(0xbdedb0, 1.8));
      const sun = new THREE.DirectionalLight(0xffeab6, 3.5);
      sun.position.set(5, 10, 3);
      scene.add(sun);
      const ground = new THREE.Mesh(
        new THREE.BoxGeometry(11, 0.65, 9),
        new THREE.MeshStandardMaterial({ color: 0x263d24, roughness: 1 }),
      );
      ground.position.y = -0.7;
      group.add(ground);
      const count = 28 * 23;
      const geometry = new THREE.ConeGeometry(0.075, 0.6, 4);
      const material = new THREE.MeshStandardMaterial({
        color: 0xb1d47a,
        roughness: 0.8,
      });
      const crops = new THREE.InstancedMesh(geometry, material, count);
      const dummy = new THREE.Object3D();
      let i = 0;
      for (let r = 0; r < 23; r++)
        for (let c = 0; c < 28; c++) {
          const x = (c - 13.5) * 0.36,
            z = (r - 11) * 0.35;
          const y = 0.15 + 0.17 * Math.sin(c * 0.37) * Math.cos(r * 0.3);
          dummy.position.set(x, y, z);
          dummy.scale.set(1, 0.75 + (0.45 * ((r * 7 + c * 3) % 13)) / 13, 1);
          dummy.updateMatrix();
          crops.setMatrixAt(i, dummy.matrix);
          crops.setColorAt(
            i++,
            new THREE.Color().setHSL(
              0.18 + 0.05 * Math.sin(r * 0.4),
              0.43,
              0.26 + ((c + r) % 5) * 0.055,
            ),
          );
        }
      group.add(crops);
      for (let row = 0; row < 7; row++) {
        const line = new THREE.Mesh(
          new THREE.BoxGeometry(10.4, 0.012, 0.035),
          new THREE.MeshBasicMaterial({
            color: 0x8fa36c,
            transparent: true,
            opacity: 0.22,
          }),
        );
        line.position.set(0, -0.3, (row - 3) * 1.2);
        group.add(line);
      }
      const nodes = [];
      for (let j = 0; j < 7; j++) {
        const angle = (j / 7) * Math.PI * 2;
        const node = new THREE.Mesh(
          new THREE.IcosahedronGeometry(0.11, 0),
          new THREE.MeshBasicMaterial({
            color: j < active ? 0xd1ed91 : 0x62705d,
          }),
        );
        node.position.set(
          Math.cos(angle) * 3.5,
          1.5 + (j % 2) * 0.5,
          Math.sin(angle) * 2.5,
        );
        group.add(node);
        nodes.push(node);
        const points = [
          node.position.clone(),
          new THREE.Vector3(node.position.x, -0.1, node.position.z),
        ];
        group.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(points),
            new THREE.LineBasicMaterial({
              color: 0x9bcf78,
              transparent: true,
              opacity: 0.45,
            }),
          ),
        );
      }
      const scan = new THREE.Mesh(
        new THREE.PlaneGeometry(11, 3),
        new THREE.MeshBasicMaterial({
          color: 0xc9ef96,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.055,
          depthWrite: false,
        }),
      );
      scan.rotation.x = -Math.PI / 2;
      scan.position.y = 0.8;
      group.add(scan);
      const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
      let mouseX = 0;
      const pointer = (e) => {
        const b = el.getBoundingClientRect();
        mouseX = (e.clientX - b.left) / b.width - 0.5;
      };
      el.addEventListener("pointermove", pointer);
      observer = new ResizeObserver(() => {
        const w = el.clientWidth,
          h = el.clientHeight;
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.render(scene, camera);
      });
      observer.observe(el);
      let last = 0;
      const draw = (t) => {
        if (disposed) return;
        if (!motion || reduceMotion.matches) return;
        frame = requestAnimationFrame(draw);
        if (t - last < 40) return;
        last = t;
        group.rotation.y =
          -0.25 + Math.sin(t * 0.00012) * 0.08 + mouseX * 0.12;
        scan.position.z = Math.sin(t * 0.00035) * 4;
        nodes.forEach((n, k) =>
          n.scale.setScalar(1 + 0.12 * Math.sin(t * 0.001 + k)),
        );
        if (document.visibilityState === "visible")
          renderer.render(scene, camera);
      };
      const resume = () => {
        cancelAnimationFrame(frame);
        if (motion && !reduceMotion.matches) frame = requestAnimationFrame(draw);
      };
      reduceMotion.addEventListener("change", resume);
      resume();
      return () => {
        disposed = true;
        cancelAnimationFrame(frame);
        reduceMotion.removeEventListener("change", resume);
        observer.disconnect();
        el.removeEventListener("pointermove", pointer);
        scene.traverse((o) => {
          o.geometry?.dispose();
          if (o.material) {
            (Array.isArray(o.material) ? o.material : [o.material]).forEach(
              (m) => m.dispose(),
            );
          }
        });
        renderer.dispose();
        renderer.domElement.remove();
      };
    } catch {
      renderer?.dispose();
      setFailed(true);
      return () => {
        disposed = true;
        cancelAnimationFrame(frame);
        observer?.disconnect();
      };
    }
  }, [active, motion]);
  return (
    <div className="field" ref={host}>
      {failed && (
        <div className="field-fallback">
          <span>◈</span>
          <p>Field observatory</p>
          <small>3D unavailable · all research controls remain active</small>
        </div>
      )}
      <div className="field-label">
        <span className="dot" /> Field illustration
      </div>
    </div>
  );
}
