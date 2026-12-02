import copy

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import settings
from app.cv.calibration import calibration_status, polygon_error
from app.cv.detector import resolve_frame_regions
from app.cv.state_machine import StationStateMachine
from app.cv.tracker import TrackedObject
from app.api.routes.cameras import update_station_zones, get_calibration_status
from app.db.database import Base
from app.db.models import Camera, Station
from app.schemas import StationZoneUpdate


def zones():
    return dict(calibrated=True, reference_video="cam_01_abcdef123456.mp4",
                reference_width=320, reference_height=180,
                rack_home_polygon=[[.1,.1],[.4,.1],[.4,.4],[.1,.4]],
                floor_drop_polygon=[[.5,.5],[.9,.5],[.9,.9],[.5,.9]],
                active_use_polygon=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]])


def test_calibration_rejects_stale_reference_and_wrong_geometry():
    data = zones()
    assert calibration_status(data, "CAM_01", data["reference_video"], (320,180))["valid"]
    assert not calibration_status(data, "CAM_01", "other.mp4")["valid"]
    assert not calibration_status(data, "CAM_01", frame_size=(640,360))["valid"]
    del data["reference_video"]
    assert not calibration_status(data)["valid"]


@pytest.mark.parametrize("points", [
    [[.1,.1],[.2,.2],[.3,.3]], [[.1,.1],[.9,.9],[.9,.1],[.1,.9]],
    [[0,0],[1,0],[float('nan'),1]], [[0,0],[1,0],[1,0],[0,1]],
])
def test_invalid_polygons_are_rejected(points):
    assert polygon_error(points)


def test_rule_workout_zone_never_limits_detection_crop():
    roi, _ = resolve_frame_regions("CAM_01", {"active_use_polygon": [[.8,.8],[1,.8],[1,1]]})
    assert min(p[0] for p in roi) < .8


def test_partial_person_at_pickup_leaves_later_restoration_attribution_ambiguous():
    machine = StationStateMachine("STA_01", zones(), restoration_confirm_frames=1)
    person = TrackedObject(1, 3, "Person", (.6, .5, .7, .8), .9, "CAM_01")
    person.partial_observation = True
    weight = TrackedObject(2, 1, "Dumbbell", (.2, .2, .25, .25), .9, "CAM_01")
    machine.step([person, weight], 0)
    machine.step([person, weight], .2)
    weight.bbox_xyxy = (.65, .65, .7, .7)
    machine.step([person, weight], .4)
    machine.step([person, weight], .6)
    person.partial_observation = False
    weight.bbox_xyxy = (.2, .2, .25, .25)
    result = machine.step([person, weight], .8)
    assert result.event_trigger == "RESTORED" and result.action_ambiguous


def test_calibration_persists_and_reloads_with_reference_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "media_dir", str(tmp_path))
    data = zones()
    source = tmp_path / "uploads" / data["reference_video"]
    source.parent.mkdir()
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320,180))
    writer.write(np.zeros((180,320,3), dtype=np.uint8))
    writer.release()
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(Camera(id="CAM_01", name="Camera", sow_view_label="View", location_zone="Gym"))
        db.add(Station(id="STA_01", code="Rack", name="Rack", sector_label="Gym", camera_id="CAM_01", equipment_type="Dumbbell",
                       non_compliant_description="Unreturned", restoration_description="Returned"))
        db.commit()
        update_station_zones("STA_01", StationZoneUpdate(polygon_zones=copy.deepcopy(data)), db)
    with Session(engine) as db:
        assert get_calibration_status("CAM_01", data["reference_video"], db)["valid"]
        # A camera's additional station must use its own saved calibration.
        db.add(Station(id="STA_EXTRA", code="Extra", name="Extra", sector_label="Gym", camera_id="CAM_01", equipment_type="Dumbbell",
                       non_compliant_description="Unreturned", restoration_description="Returned"))
        db.commit()
        assert not get_calibration_status("CAM_01", data["reference_video"], db, station_id="STA_EXTRA")["valid"]
        with pytest.raises(HTTPException) as exc:
            get_calibration_status("CAM_02", data["reference_video"], db, station_id="STA_01")
        assert exc.value.status_code == 404
        assert not get_calibration_status("CAM_01", "different.mp4", db)["valid"]
        broken = copy.deepcopy(data)
        broken["reference_width"] = 999
        with pytest.raises(HTTPException) as exc:
            update_station_zones("STA_01", StationZoneUpdate(polygon_zones=broken), db)
        assert exc.value.status_code == 422
