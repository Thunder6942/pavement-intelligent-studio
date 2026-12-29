$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3 -m venv .venv
}
& ".venv\Scripts\python.exe" -m pip install --upgrade pip
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt
if (-not (Test-Path "data\road_damage_yolo.pt")) {
    if (-not (Test-Path "data\road_damage_dataset\Data Y12 Final\data.yaml")) {
        throw "The labeled dataset is missing. Extract the included Mendeley archive into data\road_damage_dataset, then rerun setup.ps1."
    }
    & ".venv\Scripts\python.exe" train_real_model.py
}
