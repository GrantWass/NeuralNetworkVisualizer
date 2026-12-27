"use client"

import useStore from "@/components/network/lib/store";
import { Network, PHONE_SIZE } from "@/components/network/network";
import { useIsPhone } from "@/lib/useIsPhone";
import { useEffect, useState } from "react";

const Legend = () => (
  <div className="flex flex-wrap items-center justify-center gap-4 mt-3 text-xs text-gray-600 px-2">
    <div className="flex items-center gap-1.5">
      <div className="w-4 h-4 rounded-full bg-blue-400 border border-blue-600" />
      <span>Input node</span>
    </div>
    <div className="flex items-center gap-1.5">
      <div className="w-4 h-4 rounded-full bg-gray-400 border border-gray-600" />
      <span>Hidden node</span>
    </div>
    <div className="flex items-center gap-1.5">
      <div className="w-4 h-4 rounded-full bg-red-400 border border-red-800" />
      <span>Output node</span>
    </div>
    <div className="flex items-center gap-1.5">
      <div className="w-5 h-1 bg-indigo-400 rounded" />
      <span>Positive weight</span>
    </div>
    <div className="flex items-center gap-1.5">
      <div className="w-5 h-1 bg-orange-400 rounded" />
      <span>Negative weight</span>
    </div>
    <div className="flex items-center gap-1.5">
      <div className="w-5 h-1 bg-green-500 rounded" />
      <span>Weight increased</span>
    </div>
    <div className="flex items-center gap-1.5">
      <div className="w-5 h-1 bg-red-500 rounded" />
      <span>Weight decreased</span>
    </div>
    <span className="text-gray-500">Darker node = stronger activation</span>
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
        stepLayerHighlight,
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
                className="h-auto w-full max-w-[1000px] aspect-[340/420] border border-gray-300 rounded sm:w-[90%] sm:aspect-[2/1]"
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
                    stepLayerHighlight={stepLayerHighlight}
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
