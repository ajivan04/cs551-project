# cs551-project
Value Based Care - ER Simulation

## Data Zip
- mimic-iv/
    - contains admissions, patients, and procedures data
- mimic-iv-ed/
    - emerency room dataset

## Features
ESSENTIAL_FEATURES = [
    # Patient ID
    'stay_id',
    
    # Timing (for queue/priority management)
    'intime',
    'arrival_hour',
    'arrival_day_of_week', 
    'arrival_is_weekend',
    
    # Demographics
    'anchor_age',
    'gender',  # or gender_patient, not both
    'race',
    
    # Arrival context
    'arrived_by_ambulance',
    'arrived_by_helicopter',
    'walked_in',
    
    # Triage vitals (observable immediately)
    'temperature',     # from triage
    'heartrate',       # from triage
    'resprate',        # from triage
    'o2sat',           # from triage
    'sbp',             # from triage
    'dbp',             # from triage
    'pain',            # from triage
    'acuity',          # VERY IMPORTANT - 1 to 5
    
    # Clinical complexity
    'chiefcomplaint',  # may need text processing
    'num_diagnoses',
    'primary_dx_code',
    
    # Pre-existing conditions proxy
    'num_home_medications',
    'home_med_classifications',  # optional
    
    # Insurance (resource allocation consideration)
    'insurance',
]

OUTCOME_FEATURES_FOR_REWARD = [
    'disposition',           # final outcome
    'stay_duration_hours',   # efficiency
    'was_admitted_to_hospital',
    'expired_in_ed',
    'left_without_being_seen',  # quality metric
]