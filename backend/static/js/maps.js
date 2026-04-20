/* Leaflet Map Logic and Heatmap Integration */

function initializeCityMap(mapId, lat, lon) {
    const map = L.map(mapId).setView([lat, lon], 13);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap contributors'
    }).addTo(map);
    return map;
}

function addPointsToMap(map, points) {
    points.forEach(point => {
        L.marker([point.lat, point.lon]).addTo(map)
            .bindPopup(`<b>${point.title}</b><br>${point.location}`);
    });
}

function initHeatLayer(map, points) {
    // Requires leaflet-heat.js to be included
    if (typeof L.heatLayer === 'function') {
        const heat = L.heatLayer(points, {
            radius: 35,
            blur: 20,
            maxZoom: 17,
            minOpacity: 0.5,
            gradient: { 0.4: 'blue', 0.65: 'lime', 1: 'red' }
        }).addTo(map);
        return heat;
    } else {
        console.error("Leaflet Heat Plugin NOT found.");
        return null;
    }
}
