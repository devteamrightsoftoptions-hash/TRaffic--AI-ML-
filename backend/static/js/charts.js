/* Reusable Chart.js Definitions and Styles */

Chart.defaults.font.family = 'Inter, sans-serif';
Chart.defaults.color = '#94a3b8';

const chartSafeColors = [
    'rgba(249, 115, 22, 0.8)', // Orange primary
    'rgba(15, 23, 42, 0.8)',   // Dark blue secondary
    'rgba(220, 53, 69, 0.8)',  // Red for violations
    'rgba(13, 202, 240, 0.8)', // Cyan for pedestrians
    'rgba(25, 135, 84, 0.8)'   // Green for safe zones
];

function createTrendChart(ctxId, labels, dataSet, label, color) {
    const ctx = document.getElementById(ctxId).getContext('2d');
    return new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: label,
                data: dataSet,
                borderColor: color,
                borderWidth: 2,
                tension: 0.4,
                fill: true,
                backgroundColor: color + '1A' // 10% opacity
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { grid: { display: false } },
                y: { grid: { color: '#f1f5f9' }, beginAtZero: true }
            }
        }
    });
}
