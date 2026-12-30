"""Synchronous Circle erasure. Success is returned only after storage and SQL commit.

School records belong to the school, not to a staff login. Preserve their foreign
keys through a random, non-login placeholder; never cascade-delete a school or
another person's submissions when a teacher/admin deletes a Circle account.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from psycopg2 import sql
from fastapi import HTTPException

# Ordered: child records before parents. Optional feature tables are skipped only
# when absent from the schema, never when deletion raises an error.
PRIVATE_ROWS = {
    'verifyd_handle_certificates': ('identity_id',),
    'verifyd_voice_voicemail_reviews': ('recipient_identity_id',),
    'verifyd_voice_attachments': ('uploader_identity_id',),
    'verifyd_voice_messages': ('sender_identity_id',),
    'verifyd_circle_email_reply_routes': ('owner_id',),
    'verifyd_circle_email_files': ('owner_id',),
    'verifyd_circle_email_messages': ('owner_id', 'sender_id'),
    'verifyd_circle_email_folders': ('owner_id',),
    'verifyd_native_call_devices': ('identity_id',),
    'verifyd_android_call_devices': ('identity_id',),
    'verifyd_android_call_pairings': ('identity_id',),
    'verifyd_voice_push_subscriptions': ('identity_id',),
    'verifyd_voice_push_deliveries': ('identity_id',),
    'verifyd_voice_sessions': ('identity_id',),
    'verifyd_identity_media': ('identity_id',),
    'verifyd_trust_circle_members': ('owner_identity_id', 'member_identity_id'),
    'verifyd_voice_blocks': ('blocker_identity_id', 'blocked_identity_id'),
    'verifyd_circle_location_grants': ('owner_identity_id', 'viewer_identity_id'),
    'verifyd_circle_location_native_tokens': ('owner_identity_id',),
    'verifyd_circle_latest_locations': ('owner_identity_id',),
    'verifyd_circle_location_shares': ('owner_identity_id',),
    'verifyd_circle_safety_alerts': ('recipient_id', 'actor_id'),
    'verifyd_circle_safety_recipients': ('recipient_id',),
    'verifyd_circle_safety_incidents': ('sender_id',),
    'verifyd_circle_safety_zones': ('watcher_id', 'target_id'),
    'verifyd_circle_safety_settings': ('identity_id',),
    'verifyd_circle_social_links': ('owner_id',),
    'verifyd_voice_message_settings': ('identity_id',),
    'verifyd_voice_preferences': ('identity_id',),
    'verifyd_voice_voicemail_greetings': ('identity_id',),
    'verifyd_voice_voicemail_consents': ('identity_id',),
    'verifyd_voice_conversation_members': ('identity_id',),
    'verifyd_voice_calls': ('caller_identity_id', 'callee_identity_id'),
    'verifyd_voice_group_video_guest_shares': ('created_by_identity_id',),
    'verifyd_voice_group_video_recording_consents': ('identity_id',),
    'verifyd_voice_group_video_recordings': ('requested_by_identity_id',),
    'verifyd_voice_group_video_participants': ('identity_id',),
    'verifyd_voice_community_alerts': ('sender_id', 'recipient_id'),
    'verifyd_voice_community_rsvps': ('attendee_id',),
    'verifyd_voice_community_reports': ('reporter_id',),
    'verifyd_voice_community_posts': ('author_id',),
    'verifyd_voice_community_acknowledgements': ('identity_id',),
    'verifyd_voice_circle_invitations': ('invitee_id',),
    'verifyd_circle_homework_work': ('identity_id',),
    'verifyd_circle_personal_coursework': ('identity_id',),
    'verifyd_trust_point_credits': ('identity_id',),
    'verifyd_circle_rank_awards': ('identity_id',),
    'verifyd_circle_rank_profiles': ('identity_id',),
    'verifyd_circle_rank_card_requests': ('identity_id',),
    'verifyd_arcade_sessions': ('identity_id',),
    'verifyd_circle_ranked_mission_sessions': ('identity_id',),
    'verifyd_therapy_rank_sessions': ('identity_id',),
    'verifyd_circle_teacher_profiles': ('identity_id',),
    'verifyd_therapy_library_profiles': ('identity_id',),
    'verifyd_therapy_library_resources': ('author_id',),
    'verifyd_therapy_responses': ('client_id',),
    'verifyd_therapy_task_recipients': ('client_id',),
    'verifyd_therapy_members': ('client_id',),
    'verifyd_therapy_invitations': ('client_id', 'professional_id'),
    'verifyd_circle_class_submissions': ('student_id',),
    'verifyd_circle_class_members': ('student_id',),
    'verifyd_circle_class_invitations': ('student_id', 'teacher_id'),
    'verifyd_circle_assignment_audience_students': ('student_id',),
    'verifyd_class_game_completions': ('student_id',),
    'verifyd_class_game_recipients': ('student_id',),
    'verifyd_universal_handle_audit': ('identity_id',),
    'verifyd_universal_handle_privacy': ('identity_id',),
    'verifyd_universal_handle_registry': ('identity_id',),
    # Remove authorization, not schools, rosters, or another child's reports.
    'verifyd_safety_school_admin_delegations': ('identity_id',),
    'verifyd_safety_school_response_team': ('responder_id',),
    'verifyd_safety_training_members': ('identity_id',),
    'verifyd_safety_training_guardians': ('guardian_id',),
    'verifyd_safety_managed_roster_previews': ('admin_id',),
    'verifyd_safety_comms_preferences': ('guardian_id',),
    'verifyd_safety_comms_recipients': ('guardian_id',),
    'verifyd_safety_student_device_sessions': ('student_id',),
    'verifyd_safety_student_device_codes': ('student_id',),
    'verifyd_safety_student_email_bindings': ('student_id',),
    'verifyd_safety_student_email_challenges': ('student_id',),
}

# These columns are identity references, not arbitrary text to search/replace.
REFERENCE_COLUMNS = {
    'identity_id','owner_identity_id','member_identity_id','sender_identity_id',
    'caller_identity_id','callee_identity_id','uploader_identity_id',
    'recipient_identity_id','requested_by_identity_id','created_by_identity_id',
    'started_by_identity_id','ended_by_identity_id','scheduled_by_identity_id',
    'cancelled_by_identity_id','guardian_identity_id','student_identity_id',
    'child_identity_id','accepted_identity_id','circle_identity_id',
    'owner_id','sender_id','recipient_id','author_id','actor_id','student_id',
    'teacher_id','professional_id','client_id','guardian_id','child_id',
    'primary_id','backup_id','proposed_primary_id','proposed_backup_id',
    'previous_primary_id','previous_backup_id','responder_id','candidate_id',
    'applicant_id','admin_id','host_id','invitee_id','reporter_id','attendee_id',
    'watcher_id','target_id','moderator_id','last_moderator_id','reviewed_by',
    'verified_by','approved_by','created_by','updated_by','imported_by',
    'configured_by','last_recorded_by','nominated_by','assigned_by','invited_by',
    'issued_by','code_issued_by','claimed_by','requested_by','resolved_by',
    'sent_by','participant_identity',
}


def _catalog(cur):
    cur.execute("""SELECT table_name,column_name,data_type FROM information_schema.columns
        WHERE table_schema='public' AND
        (table_name LIKE 'verifyd_%' OR table_name LIKE 'circle_apple_%')""")
    tables = {}
    for r in cur.fetchall():
        tables.setdefault(r['table_name'], {})[r['column_name']] = r['data_type']
    return tables


def _where(columns):
    return sql.SQL(' OR ').join(sql.SQL('{}=%s').format(sql.Identifier(c)) for c in columns)


def _delete(cur, tables, table, columns, identity_id):
    if table not in tables:
        return
    available = [c for c in columns if c in tables[table]]
    if len(available) != len(columns):
        raise RuntimeError('Account erasure schema mismatch: ' + table)
    cur.execute(sql.SQL('DELETE FROM {} WHERE ').format(sql.Identifier(table)) +
                _where(available), [identity_id] * len(available))


def _storage_keys(cur, tables, identity_id):
    objects = set()
    sources = [
        ('verifyd_voice_attachments', 'uploader_identity_id', 'attachments'),
        ('verifyd_circle_email_files', 'owner_id', 'attachments'),
        ('verifyd_voice_voicemail_greetings', 'identity_id', 'attachments'),
        ('verifyd_voice_group_video_recordings', 'requested_by_identity_id', 'recordings'),
    ]
    for table, column, bucket_kind in sources:
        if table not in tables:
            continue
        cur.execute(sql.SQL('SELECT storage_key FROM {} WHERE {}=%s AND storage_key IS NOT NULL')
                    .format(sql.Identifier(table), sql.Identifier(column)), (identity_id,))
        objects.update((bucket_kind, r['storage_key']) for r in cur.fetchall() if r['storage_key'])
    return objects


def _erase_objects(objects):
    clients = {}
    for kind, key in sorted(objects):
        if kind not in clients:
            if kind == 'recordings':
                from trust_voice_group_video_recording import _r2_client, _r2_bucket
                clients[kind] = (_r2_client(), _r2_bucket())
            else:
                from trust_voice_attachments import _get_attachment_client, TRUST_VOICE_BUCKET
                clients[kind] = (_get_attachment_client(), TRUST_VOICE_BUCKET)
        client, bucket = clients[kind]
        # S3 DeleteObject is idempotent. Do not swallow failures or return success
        # while a private blob is still present. A failed attempt can be retried.
        client.delete_object(Bucket=bucket, Key=key)


def _scrub_copied_school_profile(cur, tables, actor):
    # School business records may reference the account without holding its PII.
    # Invitations and acknowledgements additionally copy names/email/handles.
    rules = [
        ('verifyd_safety_staff_invites', 'accepted_identity_id', {'staff_name':'Deleted account', 'staff_email':'', 'proposed_handle':''}),
        ('verifyd_safety_electronic_guardian_ack', 'guardian_identity_id', {'guardian_name':'Deleted account','guardian_email':'','relationship':''}),
        ('verifyd_safety_managed_students', 'student_identity_id', {'first_name':'Deleted','last_name':'account','proposed_handle':'','handle_lower':''}),
        ('verifyd_safety_school_applications', 'applicant_id', {'principal_name':'Deleted account','official_email':'','application_reason':''}),
        ('verifyd_safety_family_intake', 'guardian_id', {'suggested_handle':'','handle_lower':'','child_label':'','relationship':''}),
    ]
    for table, ref, fields in rules:
        if table not in tables:
            continue
        fields = {k:v for k,v in fields.items() if k in tables[table]}
        cur.execute(sql.SQL('UPDATE {} SET ').format(sql.Identifier(table)) +
            sql.SQL(',').join(sql.SQL('{}=%s').format(sql.Identifier(k)) for k in fields) +
            sql.SQL(' WHERE {}=%s').format(sql.Identifier(ref)),
            list(fields.values()) + [actor['id']])


def erase_in_transaction(cur, actor):
    """Called while holding the identity row lock in the caller's transaction."""
    identity_id = str(actor['id'])
    tables = _catalog(cur)
    # An actively running egress could recreate an erased blob. Require it to be
    # stopped before committing deletion, rather than claiming false completion.
    if 'verifyd_voice_group_video_recordings' in tables:
        cur.execute("""SELECT 1 FROM verifyd_voice_group_video_recordings
            WHERE requested_by_identity_id=%s AND status IN
            ('starting','active','recording','stopping','egress_starting') LIMIT 1""", (identity_id,))
        if cur.fetchone():
            raise HTTPException(409, detail={'message':'Stop your active recording, then confirm account deletion again. No deletion has completed.'})
    objects = _storage_keys(cur, tables, identity_id)
    # Files attached to messages sent by this account may be owned by a recipient.
    if 'verifyd_circle_email_files' in tables and 'verifyd_circle_email_messages' in tables:
        cur.execute("""SELECT f.storage_key FROM verifyd_circle_email_files f
            JOIN verifyd_circle_email_messages m ON m.mail_id=f.mail_id
            WHERE m.sender_id=%s""", (identity_id,))
        objects.update(('attachments', r['storage_key']) for r in cur.fetchall() if r['storage_key'])
        cur.execute("""DELETE FROM verifyd_circle_email_files WHERE mail_id IN
            (SELECT mail_id FROM verifyd_circle_email_messages WHERE sender_id=%s)""", (identity_id,))
    if 'verifyd_circle_email_received_events' in tables and 'verifyd_circle_email_messages' in tables:
        cur.execute("""DELETE FROM verifyd_circle_email_received_events WHERE mail_id IN
            (SELECT mail_id FROM verifyd_circle_email_messages WHERE owner_id=%s OR sender_id=%s)""", (identity_id,identity_id))
    if 'verifyd_safety_comms_posts' in tables:
        for table in ('verifyd_safety_comms_attachments','verifyd_safety_comms_recipients'):
            if table in tables:
                cur.execute(sql.SQL('DELETE FROM {} WHERE post_id IN (SELECT post_id FROM verifyd_safety_comms_posts WHERE author_id=%s)').format(sql.Identifier(table)), (identity_id,))
        _delete(cur, tables, 'verifyd_safety_comms_posts', ('author_id',), identity_id)
    if 'verifyd_voice_community_posts' in tables:
        for table in ('verifyd_voice_community_alerts','verifyd_voice_community_rsvps',
                      'verifyd_voice_community_reports','verifyd_voice_community_moderation_audit',
                      'verifyd_voice_community_moderation_cases'):
            if table in tables:
                cur.execute(sql.SQL('DELETE FROM {} WHERE post_id IN (SELECT post_id FROM verifyd_voice_community_posts WHERE author_id=%s)').format(sql.Identifier(table)), (identity_id,))
    for table, columns in PRIVATE_ROWS.items():
        _delete(cur, tables, table, columns, identity_id)
    _scrub_copied_school_profile(cur, tables, actor)
    # Remove authored content while retaining other people's classroom/clinical
    # submissions and the school's record identifiers.
    content_rules = [
        ('verifyd_circle_class_announcements','author_id',{'body':'[Deleted by account holder]'}),
        ('verifyd_circle_class_assignments','author_id',{'title':'Deleted assignment','instructions':''}),
        ('verifyd_circle_classes','teacher_id',{'title':'Deleted teacher account','join_hash':uuid.uuid4().hex}),
        ('verifyd_circle_shared_lessons','teacher_id',{'author_label':'Deleted account','title':'Deleted lesson','instructions':''}),
        ('verifyd_class_game_assignments','teacher_id',{'title':'Deleted assignment','instructions':''}),
        ('verifyd_therapy_programs','professional_id',{'title':'Deleted professional account','focus':''}),
        ('verifyd_therapy_tasks','author_id',{'title':'Deleted task','instructions':''}),
        ('verifyd_safety_incident_messages','sender_id',{'body':'[Deleted by account holder]'}),
        ('verifyd_safety_incident_school_responses','sender_id',{'body':'[Deleted by account holder]'}),
        ('verifyd_safety_training_updates','actor_id',{'message':'[Deleted by account holder]'}),
        ('verifyd_safety_training_reports','student_id',{'description':'[Deleted by account holder]'}),
        ('verifyd_safety_school_updates','author_id',{'title':'Deleted update','body':''}),
    ]
    for table, ref, fields in content_rules:
        if table not in tables:
            continue
        fields = {k:v for k,v in fields.items() if k in tables[table]}
        cur.execute(sql.SQL('UPDATE {} SET ').format(sql.Identifier(table)) +
            sql.SQL(',').join(sql.SQL('{}=%s').format(sql.Identifier(k)) for k in fields) +
            sql.SQL(' WHERE {}=%s').format(sql.Identifier(ref)), list(fields.values())+[identity_id])

    # Replace remaining references (school history, shared classes, billing
    # receipts) with a new random non-login placeholder. The original account,
    # email, handle, media, tokens and private settings are then physically removed.
    placeholder = 'vfyd_deleted_' + uuid.uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    cur.execute("""INSERT INTO verifyd_identities
        (id,email_lower,handle,handle_lower,display_name,display_emoji,
         email_verified,identity_verified,organization_verified,verification_level,
         can_receive_calls,call_privacy,status,created_at,updated_at)
        VALUES(%s,%s,%s,%s,'Deleted account','',FALSE,FALSE,FALSE,'none',
               FALSE,'nobody','deleted',%s,%s)""",
        (placeholder,placeholder+'@deleted.invalid',placeholder,placeholder,now,now))
    for table, columns in tables.items():
        if table == 'verifyd_identities':
            continue
        for column in sorted(set(columns) & REFERENCE_COLUMNS):
            if columns[column] != 'text':
                continue
            cur.execute(sql.SQL('UPDATE {} SET {}=%s WHERE {}=%s').format(
                sql.Identifier(table),sql.Identifier(column),sql.Identifier(column)),
                (placeholder,identity_id))
    cur.execute('DELETE FROM verifyd_identities WHERE id=%s', (identity_id,))
    if cur.rowcount != 1:
        raise RuntimeError('Account erasure lost its identity lock')
    # External storage failure rolls back SQL and never creates a completed
    # receipt. Previously removed blobs need no restoration: deletion was requested.
    _erase_objects(objects)
    return placeholder
