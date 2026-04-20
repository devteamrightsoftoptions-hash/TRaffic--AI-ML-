from django.db.models import Q

from violations.models import Vehicle


def normalize_plate_value(value):
    return ''.join(char for char in (value or '').upper() if char.isalnum() or char == '-')


def claimed_plate_numbers_for_user(user):
    if not getattr(user, 'is_authenticated', False):
        return []

    profile = getattr(user, 'profile', None)
    if not profile or not profile.license_number:
        return []

    normalized = normalize_plate_value(profile.license_number)
    return [normalized] if normalized else []


def user_vehicle_query(user, prefix=''):
    query = Q()
    email = (getattr(user, 'email', '') or '').strip()
    if email:
        query |= Q(**{f'{prefix}owner_email__iexact': email})

    claimed_plates = claimed_plate_numbers_for_user(user)
    if claimed_plates:
        query |= Q(**{f'{prefix}plate_number__in': claimed_plates})

    if query.children:
        return query

    return Q(pk__in=[])


def user_can_access_vehicle(user, vehicle):
    if not getattr(user, 'is_authenticated', False):
        return False

    if hasattr(user, 'profile') and user.profile.is_admin():
        return True

    if vehicle.owner_email and user.email and vehicle.owner_email.lower() == user.email.lower():
        return True

    normalized_vehicle_plate = normalize_plate_value(vehicle.plate_number)
    return normalized_vehicle_plate in claimed_plate_numbers_for_user(user)


def sync_claimed_vehicle(user, plate_number, *, owner_name='', phone=''):
    normalized_plate = normalize_plate_value(plate_number)
    if not normalized_plate:
        return None, False

    vehicle = Vehicle.objects.filter(plate_number__iexact=normalized_plate).first()
    created = False

    if vehicle is None:
        vehicle = Vehicle.objects.create(
            plate_number=normalized_plate,
            owner_name=owner_name or user.get_full_name() or user.username,
            owner_email=user.email or '',
            owner_phone=phone,
            vehicle_type='car',
        )
        created = True
        return vehicle, created

    updated_fields = []
    if vehicle.plate_number != normalized_plate:
        vehicle.plate_number = normalized_plate
        updated_fields.append('plate_number')
    if user.email and vehicle.owner_email != user.email:
        vehicle.owner_email = user.email
        updated_fields.append('owner_email')
    if owner_name and vehicle.owner_name != owner_name:
        vehicle.owner_name = owner_name
        updated_fields.append('owner_name')
    if phone and vehicle.owner_phone != phone:
        vehicle.owner_phone = phone
        updated_fields.append('owner_phone')
    if updated_fields:
        vehicle.save(update_fields=updated_fields)

    return vehicle, created
