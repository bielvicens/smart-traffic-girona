# SUMO network of the Gran Via / Eixample area of Girona

## Area

- Source bounding box in WGS84: `2.8175,41.9790,2.8255,41.9855` (`west,south,east,north`)
- OpenStreetMap extract: `data/osm/girona_gran_via_eixample.osm`
  (© OpenStreetMap contributors, ODbL)
- The conversion keeps the largest connected component usable by passenger vehicles.
- Result: 261 edges, 150 junctions and 14 traffic lights. Ten have two or three green phases and are
  controlled in the experiments; four have a single green.

It is a structural model: lanes, turns and signal plans have not been validated against the real
streets, and no demand data were used.

## Generate the network

The versioned file is the one used by every result. It was made with, from the repository root:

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

Running it again overwrites the network. Demand file names carry a signature of the network, so a
changed network gives new demand.

## Demand

The seven scenarios are in `configs/scenarios/`: `low`, `normal`, `peak`, `variable`, `incident`,
`surge` and `directional`, each with 3600 s of seeded `randomTrips` demand. After installing the
package (see the [main README](../README.md#reproduce)):

```powershell
python -m girona_traffic.scenarios normal --seed 42
```

Files are written to `simulation/generated/`, which is not versioned. `incident` uses the demand of
`normal` and `simulation/additional/incident.add.xml`, which closes an edge from 1200 to 1800 s and
reroutes vehicles.
