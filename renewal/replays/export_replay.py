"""Export an existing maspo-replay/1 recording for offline playback."""
import argparse
import json
from pathlib import Path

DISPLAY_FIELDS = {"x", "y", "z", "roll", "pitch", "heading", "vx", "vy", "vz",
                  "tas", "mach", "g", "alive", "shield"}


def playback(recording):
    if recording.get("schema") != "maspo-replay/1":
        raise ValueError("Expected a maspo-replay/1 recording")
    result = {key: recording[key] for key in ("schema", "scenario", "title", "family", "frames",
                                               "coords", "result", "validation")}
    result["view_only"] = True
    result["fields"] = {key: value for key, value in recording["fields"].items() if key in DISPLAY_FIELDS}
    result["tracks"] = {
        aircraft: {key: values for key, values in track.items() if key in DISPLAY_FIELDS}
        for aircraft, track in recording["tracks"].items()
    }
    for aircraft, track in result["tracks"].items():
        if not {"x", "y", "z"} <= track.keys():
            raise ValueError(f"Missing position in {aircraft}")
        if any(len(values) != result["frames"]["n"] for values in track.values()):
            raise ValueError(f"Inconsistent frame count in {aircraft}")
    result["aircraft"] = [{key: value for key, value in a.items() if key in {"id", "team", "airframe", "color"}}
                          for a in recording["aircraft"]]
    result["events"] = [
        {key: value for key, value in event.items() if key in {"type", "t", "ll", "aircraft", "victim", "shooter", "cause"}}
        for event in recording["events"] if event["type"] in {"kill", "crash", "shield_on", "shield_off"}
    ]
    result["battle"] = {key: value for key, value in recording["battle"].items()
                        if key in {"mode", "policy", "opponent_policy", "n_per_team", "seed", "shield"}}
    result["provenance"] = {key: value for key, value in recording["provenance"].items()
                            if key in {"created", "packages", "platform", "python"}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = json.loads(args.recording.read_text(encoding="utf-8"))
    encoded = json.dumps(playback(record), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(encoded + "\n")


if __name__ == "__main__":
    main()
