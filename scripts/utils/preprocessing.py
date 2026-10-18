def update_event_id(events, event_id):
    actual_events = {}

    for key, value in event_id.items():
        for event in events:
            if event[2] == value:
                #print(f"Event: {event}, {key} : {value}")
                actual_events.update({key : value})

    return actual_events


def balance_classes(metadata, counts, balance_method):
    if balance_method == "downsampling":
        # This balances them very rigorously, but throws away a lot of data, especially when we do not combine PAS ratings
        # Many subjects only have ~20 PAS 4 responses, so it doesn't really work very well this way? 
        # Randomly select n trials from each response
        n = counts.min()
        metadata = metadata.groupby("subjective_response").sample(
            n=n,
            random_state=99
        )
        return metadata, n