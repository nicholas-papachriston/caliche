//! Metadata filters for services that cannot apply them.
//!
//! Dripstone checks each hit with [`Filter::matches`](crate::search::Filter::matches)
//! and asks the service for more until enough hits match or the namespace has
//! no more.

#[cfg(any(
    feature = "chroma-backend",
    feature = "pinecone-backend",
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
use crate::core::{SearchQuery, SearchResult};
use crate::errors::DripstoneError;

/// Each request that found too few matches is followed by one this much larger.
const GROWTH: usize = 4;

/// How a service answers a request for the `n` nearest hits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Service {
    /// The most hits it returns.
    pub(crate) max_request: usize,
    /// Whether fewer than `n` hits always means that there are no more. If
    /// not, a larger request that brings no more hits means it.
    pub(crate) short_answer_is_all: bool,
}

/// The nearest hits that satisfy `keep`, best first: at least `wanted`, or
/// every one the service finds in the namespace.
///
/// `fetch(n)` returns the `n` nearest hits. The first request is for `first`
/// hits. The result can hold more than `wanted` hits.
///
/// # Errors
///
/// Returns an error when `fetch` fails, and when there are more hits than the
/// service returns and those it returns hold too few matches.
pub(crate) async fn matching_hits<T, Fut>(
    wanted: usize,
    first: usize,
    service: Service,
    fetch: impl Fn(usize) -> Fut,
    keep: impl Fn(&T) -> bool,
) -> Result<Vec<T>, DripstoneError>
where
    Fut: Future<Output = Result<Vec<T>, DripstoneError>>,
{
    if wanted == 0 {
        return Ok(Vec::new());
    }
    let max_request = service.max_request;
    let mut request = first.max(wanted).min(max_request);
    let mut previous = None;
    loop {
        let mut hits = fetch(request).await?;
        let returned = hits.len();
        let no_more = returned < request
            && (service.short_answer_is_all
                || request == max_request
                || previous == Some(returned));
        previous = Some(returned);
        hits.retain(|hit| keep(hit));
        if hits.len() >= wanted || no_more {
            return Ok(hits);
        }
        if request == max_request {
            return Err(DripstoneError::storage(format!(
                "the filter matches {} of the {max_request} nearest chunks, fewer than the \
                 {wanted} asked for, and the service returns no more; ask for fewer results \
                 or keep these chunks in a namespace of their own",
                hits.len()
            )));
        }
        request = request.saturating_mul(GROWTH).min(max_request);
    }
}

/// The first request to a service that cannot narrow the search itself.
#[cfg(any(
    feature = "chroma-backend",
    feature = "pinecone-backend",
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
pub(crate) const fn first_request(query: &SearchQuery) -> usize {
    query.limit.saturating_mul(GROWTH)
}

/// The best `query.limit` results that match the query's filter.
///
/// `nearest(n)` returns the `n` best results, which the service may have
/// narrowed; it returns at most `max_request`. With a filter, the first
/// request is for `first` results.
///
/// # Errors
///
/// See [`matching_hits`].
#[cfg(any(
    feature = "chroma-backend",
    feature = "pinecone-backend",
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
pub(crate) async fn search_matching<Fut>(
    query: &SearchQuery,
    first: usize,
    max_request: usize,
    nearest: impl Fn(usize) -> Fut,
) -> Result<Vec<SearchResult>, DripstoneError>
where
    Fut: Future<Output = Result<Vec<SearchResult>, DripstoneError>>,
{
    let Some(filter) = &query.filter else {
        return nearest(query.limit).await;
    };
    let service = Service {
        max_request,
        short_answer_is_all: true,
    };
    let mut results = matching_hits(
        query.limit,
        first,
        service,
        nearest,
        |hit: &SearchResult| filter.matches(&hit.chunk.metadata),
    )
    .await?;
    results.truncate(query.limit);
    for (rank, result) in results.iter_mut().enumerate() {
        result.rank = rank;
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::{Service, matching_hits};
    use crate::errors::DripstoneError;
    use std::sync::Mutex;

    /// Search a store of the numbers `0..stored`, nearest first, for multiples
    /// of ten. Returns the hits or the error, and the size of each request.
    async fn multiples_of_ten(
        stored: usize,
        wanted: usize,
        first: usize,
        max_request: usize,
    ) -> (Result<Vec<usize>, String>, Vec<usize>) {
        let requests = Mutex::new(Vec::new());
        let found = matching_hits(
            wanted,
            first,
            Service {
                max_request,
                short_answer_is_all: true,
            },
            |limit| {
                if let Ok(mut requests) = requests.lock() {
                    requests.push(limit);
                }
                async move { Ok::<_, DripstoneError>((0..stored.min(limit)).collect::<Vec<_>>()) }
            },
            |hit: &usize| hit % 10 == 0,
        )
        .await
        .map_err(|error| error.to_string());
        (found, requests.into_inner().unwrap_or_default())
    }

    #[tokio::test]
    async fn asks_for_more_until_enough_hits_match() {
        let (found, requests) = multiples_of_ten(1000, 3, 5, usize::MAX).await;
        assert_eq!(found, Ok(vec![0, 10, 20, 30, 40, 50, 60, 70]));
        assert_eq!(requests, [5, 20, 80]);
    }

    #[tokio::test]
    async fn stops_when_the_store_has_no_more() {
        let (found, requests) = multiples_of_ten(15, 3, 5, usize::MAX).await;
        assert_eq!(found, Ok(vec![0, 10]));
        assert_eq!(requests, [5, 20]);
    }

    #[tokio::test]
    async fn a_service_limit_is_an_error_and_not_a_short_result() {
        let (found, requests) = multiples_of_ten(1000, 4, 5, 30).await;
        assert_eq!(requests, [5, 20, 30]);
        let error = found.err().unwrap_or_default();
        assert!(
            error.contains("matches 3 of the 30 nearest chunks, fewer than the 4 asked for"),
            "{error}"
        );
    }

    /// A service that returns half of what it is asked for has more to give.
    #[tokio::test]
    async fn a_short_answer_is_not_the_end_for_every_service() -> Result<(), DripstoneError> {
        let service = Service {
            max_request: 1000,
            short_answer_is_all: false,
        };
        let half = |limit: usize| async move {
            Ok::<_, DripstoneError>((0..60.min(limit / 2)).collect::<Vec<usize>>())
        };
        let from_30 = |hit: &usize| *hit >= 30;
        let found = matching_hits(5, 10, service, half, from_30).await?;
        assert_eq!(found, (30..60).collect::<Vec<_>>());
        let found = matching_hits(50, 10, service, half, from_30).await?;
        assert_eq!(found, (30..60).collect::<Vec<_>>());
        Ok(())
    }

    #[tokio::test]
    async fn no_results_wanted_sends_no_request() {
        assert_eq!(multiples_of_ten(10, 0, 0, 30).await, (Ok(vec![]), vec![]));
    }
}
