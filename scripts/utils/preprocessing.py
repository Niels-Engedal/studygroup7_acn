def update_event_id(events, event_id):
    actual_events = {}

    for key, value in event_id.items():
        for event in events:
            if event[2] == value:
                #print(f"Event: {event}, {key} : {value}")
                actual_events.update({key : value})

    return actual_events
