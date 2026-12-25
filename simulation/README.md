# Girona Gran Via–Eixample SUMO scenario

## MVP area

The first digital twin covers a compact road network around Gran Via de Jaume I and the Eixample district of Girona.

- Source bounding box in WGS84: `2.8175,41.9790,2.8255,41.9855` (`west,south,east,north`)
- OpenStreetMap source: `data/osm/girona_gran_via_eixample.osm`
- Network conversion retains the largest connected component usable by passenger vehicles.
- The generated network contains 261 edges, 150 junctions, and 14 traffic-light controllers.
- The repository provides five 3,600-second, seeded passenger-demand scenarios: low, normal, peak, variable, and incident.

The network intentionally stays small enough for repeatable baseline and reinforcement-learning experiments. The OSM import is a structural model: OSM geometry, lane data, and signal metadata require later manual validation before the model can support real-world claims.

## Generate the network

From the repository root in PowerShell:

```powershell
$env:SUMO_HOME = 'C:\Program Files (x86)\Eclipse\Sumo'
& "$env:SUMO_HOME\bin\netconvert.exe" `
  --osm-files data\osm\girona_gran_via_eixample.osm `
  --output-file simulation\girona_gran_via_eixample.net.xml `
  --type-files "$env:SUMO_HOME\data\typemap\osmNetconvert.typ.xml" `
  --geometry.remove --ramps.guess --junctions.join `
  --tls.guess-signals --tls.discard-simple --tls.join --proj.utm `
  --keep-edges.by-vclass passenger --keep-edges.components 1 `
  --keep-edges.postload --remove-edges.isolated
```

## Generate scenario demand

Scenario definitions are versioned in `configs/scenarios/`. Install the package
(`pip install -e .[dev]`), then generate a demand file deterministically with:

```powershell
.\.venv\Scripts\python.exe -m girona_traffic.scenarios normal --seed 42
```

Files are written to `simulation/generated/`, which is not versioned. Their names carry a signature
of the network, the demand settings and the generator version, so a change produces a new file. The variable scenario combines low, peak, and low demand blocks. The
incident scenario also writes `simulation/additional/incident.add.xml`, which temporarily closes an
edge and reroutes passenger vehicles.

## Validation checklist

1. Confirm that vehicles enter, traverse, and leave the network without teleportation.
2. Confirm the incident closure reroutes vehicles between simulation seconds 1,200 and 1,800.
3. Inspect every imported traffic-light controller in NetEdit.
4. Record any changed lane, connection, or signal-plan assumption in this directory or an experiment
   configuration.
