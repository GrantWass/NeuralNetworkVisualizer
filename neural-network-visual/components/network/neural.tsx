"use client"

import useStore from "@/components/network/lib/store";
import { Network, PHONE_SIZE } from "@/components/network/network";
import { useIsPhone } from "@/lib/useIsPhone";
import { useEffect, useState } from "react";

const Legend = () => (
  <div className="mt-3 space-y-1.5 px-2 text-center text-xs text-gray-600">
    <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5">
      {[
        ["bg-indigo-400", "Positive weight"],
        ["bg-orange-400", "Negative weight"],
        ["bg-green-500", "Just increased"],
        ["bg-red-500", "Just decreased"],
      ].map(([color, label]) => (
        <span key={label} className="flex items-center gap-1.5">
          <span className={`h-1 w-5 rounded ${color}`} />
          {label}
        </span>
      ))}
    </div>
    <p className="text-gray-500">
      Thicker line = stronger weight. Darker neuron = more active. Click any neuron or line to look inside it.
    </p>
  </div>
);

const Graph = () => {
    const {
        network,
        setHoveredConnection,
        setHoveredNode,
        sampleIndex,
        dataset,
        originalData,
        changedConnections,
        stepFocus,
        yMean,
        yStd,
        getDisplayIndex,
    } = useStore();
    const phone = useIsPhone();
    const { width, height } = phone ? PHONE_SIZE : { width: 1000, height: 500 };


    // Flash changed connections for 2s after each training cycle
    const [flashConnections, setFlashConnections] = useState<typeof changedConnections>([]);
    const [flashKey, setFlashKey] = useState(0);

    // Flash changed connections for 2s after each training cycle.
    // Intentional reaction to a store change that needs a timer with cleanup,
    // which requires an effect rather than render-time adjustment.
    useEffect(() => {
        if (changedConnections.length > 0) {
            // eslint-disable-next-line react-hooks/set-state-in-effect
            setFlashConnections(changedConnections);
            setFlashKey(k => k + 1);
            const timer = setTimeout(() => setFlashConnections([]), 2000);
            return () => clearTimeout(timer);
        }
    }, [changedConnections]);

    return (
        <div data-tour="network-svg" className="grid place-items-center w-full mt-8 mb-2">
            <svg
                className="h-auto w-full max-w-[1000px] aspect-[340/420] border border-gray-200 bg-white rounded-xl sm:w-[90%] sm:aspect-[2/1]"
                viewBox={`0 0 ${width} ${height}`}
                preserveAspectRatio="xMidYMid meet"
            >
                <Network
                    SVGWIDTH={width}
                    SVGHEIGHT={height}
                    network={network}
                    setHoveredConnection={setHoveredConnection}
                    setHoveredNode={setHoveredNode}
                    sampleIndex={getDisplayIndex(sampleIndex)}
                    dataset={dataset}
                    original={originalData[getDisplayIndex(sampleIndex)]}
                    flashConnections={flashConnections}
                    flashKey={flashKey}
                    stepFocus={stepFocus}
                    yMean={yMean}
                    yStd={yStd}
                />
                {/* Gradient flow animation — disabled for now
                {showGradFlow && network && (
                    <GradientFlowOverlay
                        network={network}
                        SVGWIDTH={1000}
                        SVGHEIGHT={500}
                        animKey={gradAnimKey}
                        dataset={dataset}
                    />
                )}
                */}
            </svg>

            {/* Legend */}
            <Legend />


        </div>
    );
};

export default Graph;
