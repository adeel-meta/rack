from scripts.diagnose_person_tracking import evaluate


def test_diagnostic_counts_misses_false_positives_switches_and_fragmentation():
    box = [.1,.1,.3,.7]
    truth = [{"timestamp_sec": t, "people": [{"id": "A", "bbox": box}]} for t in (0,1,2)]
    rows = [
        {"timestamp_sec":0, "tracks":[{"id":1,"bbox":box}]},
        {"timestamp_sec":1, "tracks":[{"id":9,"bbox":[.7,.1,.9,.7]}]},
        {"timestamp_sec":2, "tracks":[{"id":2,"bbox":box}]},
    ]
    scores = evaluate(rows, truth)
    assert scores["id_switches"] == 1
    assert scores["track_fragmentations"] == 1
    assert scores["missed_people"] == 1
    assert scores["false_positives"] == 1
