/**
 * Build a mode-specific route map in images/peru_2026/.
 *
 * Usage: node scripts/generate_lax_mex_globe.js --mode plan
 *        node scripts/generate_lax_mex_globe.js --mode iah
 *        node scripts/generate_lax_mex_globe.js --mode sjc --output /tmp/sjc.svg
 * Requires Node 18+ the first time it runs so it can fetch D3 and the
 * public-domain Natural Earth coastline data. Both are cached in /tmp.
 */
const fs = require('fs');
const os = require('os');
const pathModule = require('path');
const {parseArgs} = require('util');
const vm = require('vm');

// ---- Tweak these -----------------------------------------------------------
const camera = {
  longitude: -80, // longitude at the middle of the globe
  latitude: -20,  // latitude at the middle of the globe
  radius: 650,
};

const COLORS = {
  PAPER: '#fcfbf8',
  LIGHT_FOCUS: '#bfdfff',
  FOCUS: '#61aaf4',
  KRAFT_LIGHT: '#faeee1',
  KRAFT: '#d4a27f',
  BOOK_CLOTH: '#cc785c',
  MANILA: '#ebdbbc',
  CLOUD_DARK: '#666663',
};

const ANNA_PLANNED_LAX = COLORS.KRAFT;
const ANNA_PLANNED_PTY = COLORS.MANILA;
const RYAN_PLANNED = COLORS.LIGHT_FOCUS;
const EXECUTED_ROUTE = COLORS.BOOK_CLOTH;

const AIRPORTS = {
  SFO: {coordinates: [-122.3790, 37.6213], labelSide: 'left'},
  SJC: {coordinates: [-121.9290, 37.3639], labelSide: 'left'},
  LAX: {coordinates: [-118.4085, 33.9416], labelSide: 'left'},
  DTW: {coordinates: [-83.3534, 42.2162], labelSide: 'right'},
  ATL: {coordinates: [-84.4277, 33.6407], labelSide: 'right'},
  IAH: {coordinates: [-95.3414, 29.9902], labelSide: 'right'},
  MEX: {coordinates: [-99.0721, 19.4361], labelSide: 'right'},
  PTY: {coordinates: [-79.3835, 9.0714], labelSide: 'right'},
  LIM: {coordinates: [-77.1143, -12.0219], labelSide: 'right'},
  AQP: {coordinates: [-71.5831, -16.3411], labelSide: 'right'},
};

const outputDirectory = pathModule.join(__dirname, '..', 'images', 'peru_2026');
const MODES = ['plan', 'dtw', 'sjc', 'iah'];

function addAnnotations(annotator, mode) {
  switch (mode) {
    case 'plan':
      annotator.annotate_ryan_dtw_atl();
      annotator.annotate_anna_lax();
      annotator.annotate_anna_mex_pty(0, '', false);
      annotator.highlight_src_dst_airports();
      break;
    case 'dtw':
      annotator.annotate_ryan_dtw_atl();
      annotator.annotate_anna_mex_pty(1);
      annotator.highlight_src_dst_airports();
      break;
    case 'sjc':
      annotator.annotate_ryan_sjc_atl();
      annotator.annotate_anna_mex_pty(2, 'bye have a great time');
      annotator.set_label_side('SFO', 'right');
      annotator.highlight_airports(['SJC', 'LIM']);
      annotator.annotate_ryan_pin('SJC');
      break;
    case 'iah':
      annotator.annotate_ryan_iah_mex_lim();
      annotator.annotate_anna_mex_pty(3);
      annotator.highlight_src_dst_airports(true);
      annotator.annotate_ryan_pin('SFO');
      break;
    default:
      throw new Error(`Unsupported mode: ${mode}`);
  }
}
// ---------------------------------------------------------------------------

const d3Url = 'https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js';
const landUrl = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson';
const d3Cache = pathModule.join(os.tmpdir(), 'd3.min.js');
const landCache = pathModule.join(os.tmpdir(), 'ne_110m_land.geojson');
const annaPhotoPath = pathModule.join(outputDirectory, 'anna_cropped.jpg');
const ryanPhotoPath = pathModule.join(outputDirectory, 'ryan_cropped.jpg');

function escapeXml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
}

async function cachedDownload(url, filename) {
  if (!fs.existsSync(filename)) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not download ${url}: ${response.status}`);
    fs.writeFileSync(filename, Buffer.from(await response.arrayBuffer()));
  }
  return fs.readFileSync(filename, 'utf8');
}

function printUsage() {
  console.log(`Usage: node scripts/generate_lax_mex_globe.js [options]

Options:
  --mode <name>    One of: plan, dtw, sjc, iah (default: plan)
  --output <path>  Override the mode-specific output path
  -h, --help       Show this help`);
}

function parseCliArgs() {
  const {values} = parseArgs({
    options: {
      mode: {type: 'string', default: 'plan'},
      output: {type: 'string'},
      help: {type: 'boolean', short: 'h', default: false},
    },
    strict: true,
  });

  if (values.help) {
    printUsage();
    return null;
  }

  if (!MODES.includes(values.mode)) {
    throw new RangeError(`--mode must be one of: ${MODES.join(', ')}`);
  }

  const outputFile = values.output
    ? pathModule.resolve(process.cwd(), values.output)
    : pathModule.join(outputDirectory, `flight-routes-${values.mode}.svg`);

  return {
    mode: values.mode,
    outputFile,
  };
}

class GlobeAnnotator {
  constructor(projection, geoPath, {annaPhotoHref, ryanPhotoHref}) {
    this.projection = projection;
    this.geoPath = geoPath;
    this.annaPhotoHref = annaPhotoHref;
    this.ryanPhotoHref = ryanPhotoHref;
    this.geodesics = [];
    this.labels = new Map();
    this.labelSides = new Map();
    this.picturePins = [];
  }

  airport(code) {
    const airport = AIRPORTS[code];
    if (!airport) throw new Error(`Unknown airport code: ${code}`);
    return airport;
  }

  // The primitive used by all itinerary methods. D3 renders a GeoJSON line
  // as a great-circle arc under an orthographic projection.
  addGeodesic(fromCode, toCode, color) {
    const route = {
      type: 'LineString',
      coordinates: [
        this.airport(fromCode).coordinates,
        this.airport(toCode).coordinates,
      ],
    };
    const path = this.geoPath(route);
    this.geodesics.push(`
      <path d="${path}" fill="none" stroke="${color}" stroke-width="9" stroke-linecap="round" opacity=".28" filter="url(#route-glow)"/>
      <path d="${path}" fill="none" stroke="${color}" stroke-width="3.2" stroke-linecap="round"/>`);
    this.addLabel(fromCode, color);
    this.addLabel(toCode, color);
  }

  addRoute(codes, color) {
    for (let index = 0; index < codes.length - 1; index += 1) {
      this.addGeodesic(codes[index], codes[index + 1], color);
    }
  }

  addProgressRoute(codes, locationIndex, plannedColor) {
    if (!Number.isInteger(locationIndex) || locationIndex < 0 || locationIndex >= codes.length) {
      throw new RangeError(`locationIndex must be an integer in [0, ${codes.length - 1}]`);
    }
    for (let index = 0; index < codes.length - 1; index += 1) {
      const color = index < locationIndex ? EXECUTED_ROUTE : plannedColor;
      this.addGeodesic(codes[index], codes[index + 1], color);
    }
    codes.forEach((code, index) => {
      this.addLabel(code, index <= locationIndex ? EXECUTED_ROUTE : plannedColor);
    });
  }

  addLabel(code, color) {
    const previousColor = this.labels.get(code);
    // Executed styling wins when an airport belongs to routes in both states.
    if (!previousColor || color === EXECUTED_ROUTE) this.labels.set(code, color);
  }

  renderMarker(code, color) {
    const [x, y] = this.projection(this.airport(code).coordinates);
    return `<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="6.5" fill="${color}" stroke="#fff" stroke-width="2.4"/>`;
  }

  renderLabel(code) {
    const airport = this.airport(code);
    const [x, y] = this.projection(airport.coordinates);
    const markerOuterRadius = 6.5 + 2.4 / 2;
    const labelGap = 3;
    const labelSide = this.labelSides.get(code) || airport.labelSide;
    const isLeft = labelSide === 'left';
    const labelOffset = markerOuterRadius + labelGap;
    const labelX = x + (isLeft ? -labelOffset : labelOffset);
    const textAnchor = isLeft ? 'end' : 'start';
    return `<text x="${labelX.toFixed(1)}" y="${y.toFixed(1)}" dy="0.35em" text-anchor="${textAnchor}" font-size="15" font-weight="700" letter-spacing="1.2" fill="#40403e" stroke="#fcfbf8" stroke-width="2.5" stroke-linejoin="round" paint-order="stroke fill">${code}</text>`;
  }

  renderGeodesics() {
    return this.geodesics.join('');
  }

  renderMarkers() {
    return [...this.labels].map(([code, color]) => this.renderMarker(code, color)).join('\n    ');
  }

  renderLabels() {
    return [...this.labels].map(([code]) => this.renderLabel(code)).join('\n    ');
  }

  addPicturePin(code, {name, imageHref, speech, color = COLORS.BOOK_CLOTH}) {
    this.airport(code);
    this.picturePins.push({code, name, imageHref, speech, color});
  }

  renderPicturePin({code, name, imageHref, speech, color}) {
    const [x, y] = this.projection(this.airport(code).coordinates);
    const avatarRadius = 24;
    const avatarX = x;
    const avatarY = y - 62;
    const markerOuterRadius = 6.5 + 2.4 / 2;
    const textX = avatarRadius + 10;
    const speechText = speech
      ? `<text x="${textX}" y="0" dy="0.35em" text-anchor="start" font-size="15" font-weight="600" letter-spacing=".2" fill="#40403e" stroke="#fcfbf8" stroke-width="3" stroke-linejoin="round" paint-order="stroke fill">${escapeXml(speech)}</text>`
      : '';
    const ariaLabel = speech ? `${name} says: ${speech}` : `${name} at ${code}`;
    return `<g role="img" aria-label="${escapeXml(ariaLabel)}">
      <line x1="${x.toFixed(1)}" y1="${(y - markerOuterRadius).toFixed(1)}" x2="${avatarX.toFixed(1)}" y2="${(avatarY + avatarRadius).toFixed(1)}" stroke="${color}" stroke-width="2.5" stroke-linecap="round"/>
      <g transform="translate(${avatarX.toFixed(1)} ${avatarY.toFixed(1)})">
        <circle r="${avatarRadius + 2}" fill="#fcfbf8" stroke="${color}" stroke-width="2"/>
        <image href="${imageHref}" x="-${avatarRadius}" y="-${avatarRadius}" width="${avatarRadius * 2}" height="${avatarRadius * 2}" preserveAspectRatio="xMidYMid slice" clip-path="url(#avatar-clip)"/>
        <circle r="${avatarRadius}" fill="none" stroke="${color}" stroke-width="2"/>
        ${speechText}
      </g>
    </g>`;
  }

  renderPicturePins() {
    return this.picturePins.map((pin) => this.renderPicturePin(pin)).join('\n    ');
  }

  annotate_ryan_dtw_atl() {
    this.addRoute(['SFO', 'DTW', 'ATL', 'LIM'], RYAN_PLANNED);
  }

  annotate_anna_lax() {
    this.addRoute(['SFO', 'LAX', 'LIM'], ANNA_PLANNED_LAX);
  }

  annotate_anna_mex_pty(locationIndex, speech = '', includePin = true) {
    const itinerary = ['SFO', 'MEX', 'PTY', 'LIM'];
    this.addProgressRoute(itinerary, locationIndex, ANNA_PLANNED_PTY);
    if (includePin) {
      this.addPicturePin(itinerary[locationIndex], {
        name: 'Anna',
        imageHref: this.annaPhotoHref,
        speech,
      });
    }
  }

  annotate_ryan_pin(code, speech = '') {
    this.addPicturePin(code, {
      name: 'Ryan',
      imageHref: this.ryanPhotoHref,
      speech,
      color: COLORS.FOCUS,
    });
  }

  annotate_ryan_sjc_atl() {
    this.addRoute(['SJC', 'ATL', 'LIM'], RYAN_PLANNED);
  }

  annotate_ryan_iah_mex_lim() {
    this.addRoute(['SFO', 'IAH', 'MEX', 'LIM', 'AQP'], RYAN_PLANNED);
  }

  set_label_side(code, side) {
    this.airport(code);
    if (!['left', 'right'].includes(side)) throw new Error(`Unsupported label side: ${side}`);
    this.labelSides.set(code, side);
  }

  highlight_airports(airportCodes) {
    airportCodes.forEach((code) => {
      this.airport(code);
      this.labels.delete(code);
      this.labels.set(code, COLORS.CLOUD_DARK);
    });
  }

  highlight_src_dst_airports(include_aqp = false) {
    const airportCodes = include_aqp ? ['SFO', 'LIM', 'AQP'] : ['SFO', 'LIM'];
    this.highlight_airports(airportCodes);
  }
}

async function main() {
  const cliOptions = parseCliArgs();
  if (!cliOptions) return;

  const [d3Source, landSource] = await Promise.all([
    cachedDownload(d3Url, d3Cache),
    cachedDownload(landUrl, landCache),
  ]);
  const sandbox = {};
  vm.runInNewContext(d3Source, sandbox);
  const d3 = sandbox.d3;
  const land = JSON.parse(landSource);

  const width = 900;
  const height = 620;
  const cx = 600;
  const cy = 650;
  const projection = d3.geoOrthographic()
    .rotate([-camera.longitude, -camera.latitude])
    .translate([cx, cy])
    .scale(camera.radius)
    .precision(0.25)
    .clipAngle(90);
  const geoPath = d3.geoPath(projection);
  const annaPhotoHref = `data:image/jpeg;base64,${fs.readFileSync(annaPhotoPath).toString('base64')}`;
  const ryanPhotoHref = `data:image/jpeg;base64,${fs.readFileSync(ryanPhotoPath).toString('base64')}`;
  const annotator = new GlobeAnnotator(projection, geoPath, {annaPhotoHref, ryanPhotoHref});
  addAnnotations(annotator, cliOptions.mode);

  const stars = [
    [42,72,1.2,.56],[91,191,.9,.42],[144,47,1.4,.7],[198,113,.8,.42],
    [256,55,.9,.55],[311,104,1.1,.54],[346,34,.7,.5],[557,58,1.2,.62],
    [622,114,.8,.45],[676,46,1.3,.62],[739,91,.7,.5],[810,52,1.1,.48],
    [853,172,.9,.56],[68,434,.8,.48],[125,531,1.2,.57],[198,578,.7,.42],
    [719,552,1,.48],[781,493,1.3,.56],[845,565,.7,.47],[65,284,.7,.44],
  ].map(([x,y,r,o]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="#fff" opacity="${o}"/>`).join('\n    ');

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc">
  <title id="title">Flight routes across the Americas: ${cliOptions.mode} mode</title>
  <desc id="desc">An orthographic view of Earth annotated with planned and executed great-circle flight routes for the ${cliOptions.mode} itinerary.</desc>
  <defs>
    <!-- Change these gradients to restyle space, water, and land. -->
    <radialGradient id="space" cx="50%" cy="47%" r="72%">
      <stop offset="0" stop-color="${COLORS.PAPER}"/><stop offset="1" stop-color="${COLORS.PAPER}"/>
    </radialGradient>
    <radialGradient id="ocean" cx="35%" cy="26%" r="82%">
      <stop offset="0" stop-color="#bfbfba"/><stop offset="1" stop-color="#bfbfba"/>
    </radialGradient>
    <linearGradient id="land" x1="20%" y1="10%" x2="83%" y2="92%">
      <stop offset="0" stop-color="${COLORS.KRAFT_LIGHT}"/><stop offset="1" stop-color="${COLORS.KRAFT_LIGHT}"/>
    </linearGradient>
    <radialGradient id="shade" cx="30%" cy="24%" r="78%">
      <stop offset=".48" stop-color="#000" stop-opacity="0"/><stop offset=".82" stop-color="#000" stop-opacity=".12"/><stop offset="1" stop-color="#000" stop-opacity=".56"/>
    </radialGradient>
    <filter id="land-shadow" x="-15%" y="-15%" width="130%" height="130%"><feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#02111c" flood-opacity=".55"/></filter>
    <filter id="route-glow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="5" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    <clipPath id="globe-clip"><circle cx="${cx}" cy="${cy}" r="${camera.radius}"/></clipPath>
    <clipPath id="avatar-clip"><circle cx="0" cy="0" r="24"/></clipPath>
  </defs>

  <rect width="${width}" height="${height}" fill="url(#space)"/>
  <g aria-hidden="true">${stars}</g>
  <circle cx="${cx}" cy="${cy}" r="${camera.radius}" fill="url(#ocean)"/>

  <g clip-path="url(#globe-clip)">
    <path d="${geoPath(d3.geoGraticule10())}" fill="none" stroke="#c6e7ee" stroke-width=".65" stroke-opacity=".16"/>
    <path d="${geoPath(land)}" fill="url(#land)" stroke="#d8d1a2" stroke-width=".65" stroke-opacity=".45" stroke-linejoin="round" filter="url(#land-shadow)"/>
    <circle cx="${cx}" cy="${cy}" r="${camera.radius}" fill="url(#shade)" pointer-events="none"/>
    ${annotator.renderGeodesics()}
    ${annotator.renderMarkers()}
  </g>

  <g font-family="Colfax AI, Source Sans Pro, system-ui, sans-serif" fill="#fff">
    ${annotator.renderLabels()}
    ${annotator.renderPicturePins()}
  </g>
</svg>
`;

  fs.mkdirSync(pathModule.dirname(cliOptions.outputFile), {recursive: true});
  fs.writeFileSync(cliOptions.outputFile, svg);
  console.log(`Wrote ${cliOptions.outputFile}`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
