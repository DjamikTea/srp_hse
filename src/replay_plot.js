const chart = document.getElementById('chart');
const widget = window.frameElement.closest('.replay-chart');
const config = {
    responsive: true,
    scrollZoom: true,
    doubleClick: 'autosize',
    displaylogo: false,
    modeBarButtonsToRemove: ['select2d', 'lasso2d'],
};

let receivedFrame;
let drawing = false;
let zoomRevision = 0;
let paused = false;
let pausedDragMode = 'pan';

function sendZoom(change) {
    if (change.dragmode && paused) {
        pausedDragMode = change.dragmode;
        Plotly.relayout(chart, { 'yaxis.fixedrange': pausedDragMode === 'pan' });
    }
    const message = {};
    if (paused && pausedDragMode === 'pan' && change['xaxis.autorange'] === true) {
        message.resetY = true;
    }
    for (const [name, axis] of [['X', 'xaxis'], ['Y', 'yaxis']]) {
        if (change[`${axis}.autorange`] === true) {
            message[`reset${name}`] = true;
            continue;
        }
        const range = change[`${axis}.range`] ?? [
            change[`${axis}.range[0]`], change[`${axis}.range[1]`],
        ];
        if (range.every(Number.isFinite) && range[1] > range[0]) {
            message[`${name.toLowerCase()}Range`] = range;
        }
    }
    if (Object.keys(message).length === 0) return;

    const input = widget.querySelector('.replay-chart-zoom input');
    input.value = JSON.stringify({ ...message, revision: ++zoomRevision });
    input.dispatchEvent(new Event('input', { bubbles: true }));
}

function currentFrame() {
    return widget.querySelector('.replay-chart-data [data-figure]');
}

async function draw() {
    const frame = currentFrame();
    if (drawing || !frame || frame === receivedFrame) return;

    const firstRender = !receivedFrame;
    receivedFrame = frame;
    drawing = true;
    try {
        const { data, layout } = JSON.parse(frame.dataset.figure);
        paused = layout.dragmode === 'pan';
        if (paused) {
            layout.dragmode = pausedDragMode;
            layout.yaxis.fixedrange = pausedDragMode === 'pan';
        } else {
            pausedDragMode = 'pan';
        }
        await Plotly.react(chart, data, layout, config);
        if (firstRender) chart.on('plotly_relayout', sendZoom);
    } finally {
        drawing = false;
        // Playback can publish another frame before Plotly finishes drawing.
        if (currentFrame() !== frame) draw();
    }
}

const changes = new MutationObserver(draw);
changes.observe(widget, { childList: true, subtree: true });
window.addEventListener('pagehide', () => changes.disconnect(), { once: true });
draw();
