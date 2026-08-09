"""Seeds demo appointment data (locations, doctors, slots) for every clinic in clinics/.

DESTRUCTIVE AND RESEEDING, not idempotent: running this wipes clinic_locations, doctors, slots,
and bookings entirely and regenerates from scratch. Chosen over idempotent upserts because slot
availability is supposed to look different (a fresh random mix of booked/available) each time you
want a clean demo state, and reconciling "does this slot still make sense" against a moving
21-day rolling window adds real complexity for a script whose only job is generating throwaway
demo data. Never point this at a database with real bookings you care about.

Run: python seed_slots.py
"""
import random
import sys
from datetime import datetime, timedelta, timezone

import config
import store

OPERATING_START_HOUR = 10
OPERATING_END_HOUR = 19  # last slot starts at 18:30, ends 19:00
SLOT_MINUTES = 30
DAYS_AHEAD = 21
BOOKED_FRACTION_RANGE = (0.30, 0.50)

# Per-clinic operational data: locations and doctors. Deliberately separate from clinics/*.json --
# the clinic config is what the counsellor persona knows and says (ethos, treatments, general
# pricing); this is the real bookable calendar backing the appointment tools, which
# get_appointment_details reads from directly rather than from static config text.
CLINIC_SEED_DATA = {
    "evoke_hair": {
        "locations": [
            {"name": "Koramangala, Bengaluru", "address": "80 Feet Road, Koramangala, Bengaluru (placeholder)"},
            {"name": "Andheri West, Mumbai", "address": "Link Road, Andheri West, Mumbai (placeholder)"},
        ],
        "doctors": [
            {"name": "Dr. Priya Sharma", "credentials": "MD Dermatology", "location": 0},
            {"name": "Dr. Arjun Mehta", "credentials": "MBBS, Diploma in Trichology", "location": 0},
            {"name": "Dr. Kavita Rao", "credentials": "MD Dermatology", "location": 1},
        ],
    },
    "brightsmile_dental": {
        "locations": [
            {"name": "Indiranagar, Bengaluru", "address": "100 Feet Road, Indiranagar, Bengaluru (placeholder)"},
            {"name": "Powai, Mumbai", "address": "Central Avenue, Powai, Mumbai (placeholder)"},
        ],
        "doctors": [
            {"name": "Dr. Rohan Desai", "credentials": "BDS, MDS Endodontics", "location": 0},
            {"name": "Dr. Ananya Iyer", "credentials": "BDS, MDS Orthodontics", "location": 0},
            {"name": "Dr. Sameer Khan", "credentials": "BDS", "location": 1},
        ],
    },
    "lumina_skin": {
        "locations": [
            {"name": "Bandra, Mumbai", "address": "Hill Road, Bandra, Mumbai (placeholder)"},
            {"name": "Indiranagar, Bengaluru", "address": "CMH Road, Indiranagar, Bengaluru (placeholder)"},
        ],
        "doctors": [
            {"name": "Dr. Neha Kapoor", "credentials": "MD Dermatology", "location": 0},
            {"name": "Dr. Vikram Nair", "credentials": "MD Dermatology, Fellowship in Laser Medicine", "location": 1},
        ],
    },
    "newleaf_ivf": {
        "locations": [
            {"name": "Powai, Mumbai", "address": "Central Avenue, Powai, Mumbai (placeholder)"},
            {"name": "Whitefield, Bengaluru", "address": "ITPL Main Road, Whitefield, Bengaluru (placeholder)"},
        ],
        "doctors": [
            {"name": "Dr. Meera Bhatt", "credentials": "MD, DNB Reproductive Medicine", "location": 0},
            {"name": "Dr. Aditya Rao", "credentials": "MD, Fellowship in Reproductive Endocrinology", "location": 1},
        ],
    },
}


def _wipe_appointment_tables(conn):
    conn.execute("DELETE FROM bookings")
    conn.execute("DELETE FROM slots")
    conn.execute("DELETE FROM doctors")
    conn.execute("DELETE FROM clinic_locations")
    conn.commit()


def _generate_slots_for_doctor(conn, clinic_id, location_id, doctor_id, now):
    # One booked-fraction draw per doctor, not per slot -- gives natural variation across doctors
    # (some busier than others) while keeping each doctor's own calendar consistently patchy
    # rather than re-rolling the odds on every single 30-minute increment.
    booked_fraction = random.uniform(*BOOKED_FRACTION_RANGE)
    created = 0
    for day_offset in range(DAYS_AHEAD):
        day = (now + timedelta(days=day_offset)).replace(hour=0, minute=0, second=0, microsecond=0)
        if day.weekday() == 6:  # Sunday: closed
            continue
        hour, minute = OPERATING_START_HOUR, 0
        while hour < OPERATING_END_HOUR:
            start_time = day.replace(hour=hour, minute=minute)
            if start_time > now:  # skip slots already in the past for "today"
                status = "booked" if random.random() < booked_fraction else "available"
                store.create_slot(conn, clinic_id, location_id, doctor_id, start_time.isoformat(), SLOT_MINUTES, status)
                created += 1
            minute += SLOT_MINUTES
            if minute >= 60:
                minute -= 60
                hour += 1
    return created


def seed(db_path=None):
    conn = store.get_connection(db_path) if db_path else store.get_connection()
    print("Wiping existing clinic_locations / doctors / slots / bookings ...", file=sys.stderr)
    _wipe_appointment_tables(conn)

    now = datetime.now(timezone.utc)
    clinic_ids = config.list_clinics()
    total_slots = 0
    for clinic_id in clinic_ids:
        seed_data = CLINIC_SEED_DATA.get(clinic_id)
        if seed_data is None:
            print(f"  (skipping {clinic_id}: no seed data defined in CLINIC_SEED_DATA)", file=sys.stderr)
            continue
        location_records = [
            store.create_location(conn, clinic_id, loc["name"], loc["address"])
            for loc in seed_data["locations"]
        ]
        for doc in seed_data["doctors"]:
            location = location_records[doc["location"]]
            doctor_record = store.create_doctor(conn, clinic_id, doc["name"], doc["credentials"], location["location_id"])
            n = _generate_slots_for_doctor(conn, clinic_id, location["location_id"], doctor_record["doctor_id"], now)
            total_slots += n
            print(f"  {clinic_id}: {doctor_record['name']} @ {location['name']} -> {n} slots", file=sys.stderr)

    conn.close()
    print(f"Done. {total_slots} slots created across {len(clinic_ids)} clinics.", file=sys.stderr)


if __name__ == "__main__":
    seed()
