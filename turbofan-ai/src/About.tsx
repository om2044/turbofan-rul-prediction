import { BookOpen, Box, FlaskConical, GraduationCap } from 'lucide-react'
import { External, Panel, Title } from './UI'
export default function About() {
  return (
    <>
      <Title tag="Project documentation" title="About the lab">
        An academic engineering project connecting reproducible model evaluation
        with private, browser-based inference.
      </Title>
      <section className="institution">
        <GraduationCap size={38} />
        <div>
          <div className="eyebrow">Academic programme</div>
          <h2>ENSA Agadir</h2>
          <p>
            École Nationale des Sciences Appliquées d’Agadir · Université Ibn
            Zohr
          </p>
          <span>Engineering cycle / SDBDIA 3</span>
        </div>
      </section>
      <div className="grid-two">
        <Panel title="Study design" action={<FlaskConical size={20} />}>
          <p>
            Estimate remaining useful life from multivariate engine
            measurements. The study reproduces Sahoo’s FD001 LSTM in PyTorch,
            compares equal-budget grid and random searches, and checks seed
            variability on a held-out fleet.
          </p>
          <p>
            Inference uses the last available 30-cycle window, a train-fitted
            scaler and frozen seed-34 weights.
          </p>
        </Panel>
        <Panel title="Scope & limitations" action={<BookOpen size={20} />}>
          <p>
            FD001 is a simulation with one operating condition and one
            degradation mode. Accuracy on other fleets, faults or real aircraft
            remains unverified.
          </p>
          <p>
            The 125-cycle training cap limits long-horizon information.
            Estimates are signed and unbounded. Synthetic examples have no known
            failure time.
          </p>
        </Panel>
      </div>
      <Panel
        title="Scientific references"
        note="Dataset, reference implementation and research context"
      >
        <div className="references">
          <External href="https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data">
            NASA · C-MAPSS Jet Engine Simulated Data
          </External>
          <External href="https://doi.org/10.1109/PHM.2008.4711414">
            Saxena et al. (2008) · Run-to-failure simulation
          </External>
          <External href="https://doi.org/10.5281/zenodo.5890595">
            Sahoo · Data-driven RUL prediction
          </External>
          <External href="https://github.com/biswajitsahoo1111/rul_codes_open/tree/6744186f62f6ca04118d8d5fb88d428b343f66ff">
            Reference GitHub repository · rul_codes_open
          </External>
          <External href="https://doi.org/10.1109/I-SMAC61858.2024.10714701">
            Nimma et al. (2024) · Industrial maintenance motivation
          </External>
          <External href="https://doi.org/10.3390/su14063387">
            Abidi et al. (2022) · Predictive maintenance planning
          </External>
        </div>
      </Panel>
      <Panel title="Technology & credits" action={<Box size={20} />}>
        <p>
          PyTorch models exported to ONNX. React, TypeScript, Vite and Tailwind
          CSS power the interface. Recharts renders the plots. ONNX Runtime Web
          performs inference in a Web Worker using WebAssembly.
        </p>
        <p>
          The original turbofan drawing accompanies locally served Barlow and
          IBM Plex Mono fonts and Lucide icons. The public examples are
          synthetic. Imported CSVs remain in session memory.
        </p>
        <div className="references">
          <External href="./licenses/Sahoo.txt">Reference code · MIT</External>
          <External href="./licenses/ONNX-Runtime-LICENSE.txt">
            ONNX Runtime · MIT
          </External>
          <External href="./licenses/ONNX-Runtime-ThirdPartyNotices.txt">
            ONNX third-party notices
          </External>
          <External href="./licenses/Dependencies.txt">
            Frontend, fonts & icon licenses
          </External>
        </div>
      </Panel>
    </>
  )
}
