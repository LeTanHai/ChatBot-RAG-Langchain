"""
Vector Store Evaluation System
Evaluates the quality and relevance of retrieved context from vector store.
"""
from typing import List, Dict, Any, Optional, Tuple
import time
from dataclasses import dataclass, asdict
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
import json


@dataclass
class RetrievalMetrics:
    """Metrics for a single retrieval evaluation."""
    query: str
    num_results: int
    avg_score: float
    min_score: float
    max_score: float
    retrieval_time: float
    relevance_scores: List[float]  # LLM-judged relevance (0-1)
    avg_relevance: float
    context_quality: str  # "excellent", "good", "fair", "poor"
    missing_info: List[str]  # What information is missing
    redundancy_score: float  # 0-1, higher means more redundant


@dataclass
class EvaluationReport:
    """Complete evaluation report for vector store."""
    total_queries: int
    avg_retrieval_time: float
    avg_relevance_score: float
    excellent_retrievals: int
    good_retrievals: int
    fair_retrievals: int
    poor_retrievals: int
    query_metrics: List[RetrievalMetrics]
    recommendations: List[str]
    overall_quality: str


class VectorStoreEvaluator:
    """
    Evaluates vector store quality using LLM-based relevance scoring
    and retrieval metrics.
    """
    
    RELEVANCE_PROMPT = """You are an expert at evaluating medical information retrieval quality.

Given a medical query and a retrieved document chunk, rate the relevance and quality of the chunk.

**Query:** {query}

**Retrieved Chunk:**
{chunk}

**Evaluation Criteria:**
1. **Relevance**: Does this chunk directly answer or relate to the query?
2. **Completeness**: Does it provide sufficient detail?
3. **Accuracy**: Is the information medically sound?
4. **Clarity**: Is it easy to understand?

Respond in JSON format:
{{
    "relevance_score": 0.0-1.0,
    "explanation": "Brief explanation of the score",
    "useful": true/false,
    "missing_info": ["what information is missing"],
    "quality": "excellent|good|fair|poor"
}}"""

    CONTEXT_QUALITY_PROMPT = """You are an expert at evaluating the overall quality of retrieved medical context.

**Query:** {query}

**All Retrieved Chunks:**
{all_chunks}

**Evaluation Guidelines:**
1. Do these chunks provide **useful, relevant information** to help answer the query?
2. Consider them GOOD if they provide helpful context, even if not 100% complete
3. Only mark POOR if chunks are mostly irrelevant or misleading
4. Check for redundant information across chunks

**Quality Ratings:**
- **excellent**: Directly and comprehensively answers the query with clear, actionable information
- **good**: Provides useful, relevant information that helps answer the query (even if not fully comprehensive)
- **fair**: Partially relevant with some useful information but missing key details
- **poor**: Mostly irrelevant or doesn't help answer the query

Respond in JSON format:
{{
    "can_answer_query": true/false,
    "completeness_score": 0.0-1.0,
    "redundancy_score": 0.0-1.0,
    "missing_critical_info": ["list missing info"],
    "overall_quality": "excellent|good|fair|poor",
    "recommendations": ["how to improve retrieval"]
}}"""

    def __init__(self, vector_store, retriever, llm: BaseChatModel):
        """
        Initialize evaluator.
        
        Args:
            vector_store: Vector store instance
            retriever: MedicalRetriever instance
            llm: Language model for relevance scoring
        """
        self.vector_store = vector_store
        self.retriever = retriever
        self.llm = llm
    
    def evaluate_single_retrieval(
        self, 
        query: str, 
        top_k: int = 5
    ) -> RetrievalMetrics:
        """
        Evaluate a single query retrieval.
        
        Args:
            query: Search query
            top_k: Number of results to retrieve
            
        Returns:
            RetrievalMetrics for this query
        """
        print(f"\n🔍 Evaluating: '{query}'")
        
        # Measure retrieval time
        start_time = time.time()
        results = self.retriever.retrieve_medical_info(query=query, top_k=top_k)
        retrieval_time = time.time() - start_time
        
        raw_results = results.get('results', [])
        
        if not raw_results:
            print("  ⚠️  No results retrieved")
            return RetrievalMetrics(
                query=query,
                num_results=0,
                avg_score=0.0,
                min_score=0.0,
                max_score=0.0,
                retrieval_time=retrieval_time,
                relevance_scores=[],
                avg_relevance=0.0,
                context_quality="poor",
                missing_info=["No results found"],
                redundancy_score=0.0
            )
        
        # Extract scores
        scores = [r.get('score', 0.0) for r in raw_results]
        
        print(f"  📊 Retrieved {len(raw_results)} chunks in {retrieval_time:.2f}s")
        print(f"  📈 Similarity scores: {min(scores):.3f} - {max(scores):.3f} (avg: {sum(scores)/len(scores):.3f})")
        
        # Evaluate relevance with LLM
        relevance_scores = []
        missing_info = []
        quality_ratings = []
        
        for i, result in enumerate(raw_results[:3]):  # Evaluate top 3 only
            chunk = result.get('document', result.get('text', ''))
            
            try:
                prompt = self.RELEVANCE_PROMPT.format(query=query, chunk=chunk)
                response = self.llm.invoke([HumanMessage(content=prompt)])
                
                # Parse JSON response
                eval_data = self._parse_json_response(response.content)
                relevance_scores.append(eval_data.get('relevance_score', 0.5))
                quality_ratings.append(eval_data.get('quality', 'fair'))
                
                if not eval_data.get('useful', True):
                    missing_info.extend(eval_data.get('missing_info', []))
                
                print(f"  ✓ Chunk {i+1}: Relevance={eval_data.get('relevance_score', 0):.2f} ({eval_data.get('quality', 'fair')})")
                
            except Exception as e:
                print(f"  ⚠️  Chunk {i+1}: LLM evaluation failed: {e}")
                relevance_scores.append(0.5)
        
        # Overall context quality
        all_chunks = "\n\n---\n\n".join([
            r.get('document', r.get('text', ''))[:500] 
            for r in raw_results
        ])
        
        try:
            prompt = self.CONTEXT_QUALITY_PROMPT.format(
                query=query, 
                all_chunks=all_chunks
            )
            response = self.llm.invoke([HumanMessage(content=prompt)])
            quality_data = self._parse_json_response(response.content)
            
            context_quality = quality_data.get('overall_quality', 'fair')
            redundancy_score = quality_data.get('redundancy_score', 0.5)
            missing_info.extend(quality_data.get('missing_critical_info', []))
            
            print(f"  🎯 Overall Quality: {context_quality} (redundancy: {redundancy_score:.2f})")
            
        except Exception as e:
            print(f"  ⚠️  Overall quality evaluation failed: {e}")
            context_quality = "fair"
            redundancy_score = 0.5
        
        return RetrievalMetrics(
            query=query,
            num_results=len(raw_results),
            avg_score=sum(scores) / len(scores),
            min_score=min(scores),
            max_score=max(scores),
            retrieval_time=retrieval_time,
            relevance_scores=relevance_scores,
            avg_relevance=sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0,
            context_quality=context_quality,
            missing_info=list(set(missing_info)),
            redundancy_score=redundancy_score
        )
    
    def evaluate_test_queries(
        self, 
        test_queries: List[str], 
        top_k: int = 5
    ) -> EvaluationReport:
        """
        Evaluate vector store using a set of test queries.
        
        Args:
            test_queries: List of test queries
            top_k: Number of results per query
            
        Returns:
            Complete evaluation report
        """
        print("=" * 80)
        print("🔬 VECTOR STORE EVALUATION")
        print("=" * 80)
        
        all_metrics = []
        
        for query in test_queries:
            metrics = self.evaluate_single_retrieval(query, top_k)
            all_metrics.append(metrics)
        
        # Calculate aggregate metrics
        excellent = sum(1 for m in all_metrics if m.context_quality == "excellent")
        good = sum(1 for m in all_metrics if m.context_quality == "good")
        fair = sum(1 for m in all_metrics if m.context_quality == "fair")
        poor = sum(1 for m in all_metrics if m.context_quality == "poor")
        
        avg_retrieval_time = sum(m.retrieval_time for m in all_metrics) / len(all_metrics)
        avg_relevance = sum(m.avg_relevance for m in all_metrics) / len(all_metrics)
        
        # Determine overall quality (more balanced thresholds)
        if excellent >= len(test_queries) * 0.5:
            overall_quality = "EXCELLENT"
        elif (excellent + good) >= len(test_queries) * 0.5:
            overall_quality = "GOOD"
        elif (excellent + good + fair) >= len(test_queries) * 0.6:
            overall_quality = "FAIR"
        else:
            overall_quality = "POOR"
        
        # Generate recommendations
        recommendations = self._generate_recommendations(all_metrics)
        
        report = EvaluationReport(
            total_queries=len(test_queries),
            avg_retrieval_time=avg_retrieval_time,
            avg_relevance_score=avg_relevance,
            excellent_retrievals=excellent,
            good_retrievals=good,
            fair_retrievals=fair,
            poor_retrievals=poor,
            query_metrics=all_metrics,
            recommendations=recommendations,
            overall_quality=overall_quality
        )
        
        self._print_report(report)
        
        return report
    
    def _generate_recommendations(self, metrics: List[RetrievalMetrics]) -> List[str]:
        """Generate actionable recommendations based on metrics."""
        recommendations = []
        
        # Check retrieval speed
        avg_time = sum(m.retrieval_time for m in metrics) / len(metrics)
        if avg_time > 1.0:
            recommendations.append("⚡ Retrieval is slow. Consider indexing optimization or using Qdrant Cloud.")
        
        # Check relevance scores
        avg_relevance = sum(m.avg_relevance for m in metrics) / len(metrics)
        if avg_relevance < 0.5:
            recommendations.append("📚 Low relevance scores. Consider improving chunk size, using semantic chunking, or adding more documents.")
        elif avg_relevance >= 0.7:
            recommendations.append("✅ Good relevance scores! Chunks are well-matched to queries.")
        
        # Check for missing information
        all_missing = []
        for m in metrics:
            all_missing.extend(m.missing_info)
        
        if len(all_missing) > len(metrics) * 3:
            recommendations.append("🔍 Frequent missing information. Add more comprehensive medical documents to cover knowledge gaps.")
        
        # Check redundancy
        avg_redundancy = sum(m.redundancy_score for m in metrics) / len(metrics)
        if avg_redundancy > 0.7:
            recommendations.append("📊 High redundancy. Consider adjusting chunk overlap or using MMR (Maximal Marginal Relevance) for diversity.")
        
        # Check poor quality retrievals
        poor_count = sum(1 for m in metrics if m.context_quality == "poor")
        if poor_count > len(metrics) * 0.4:
            recommendations.append("⚠️  Many poor quality retrievals. Review embedding model and chunking strategy.")
        
        # Check good/excellent performance
        excellent_count = sum(1 for m in metrics if m.context_quality == "excellent")
        good_count = sum(1 for m in metrics if m.context_quality == "good")
        if (excellent_count + good_count) >= len(metrics) * 0.5:
            recommendations.append("✅ Strong retrieval performance! Most queries return useful results.")
        
        if not recommendations:
            recommendations.append("✅ Vector store is performing reasonably well.")
        
        return recommendations
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from LLM response, handling markdown code blocks."""
        try:
            # Remove markdown code blocks if present
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            return json.loads(response.strip())
        except Exception as e:
            print(f"    ⚠️  JSON parse error: {e}")
            return {}
    
    def _print_report(self, report: EvaluationReport):
        """Print evaluation report to console."""
        print("\n" + "=" * 80)
        print("📊 EVALUATION REPORT")
        print("=" * 80)
        
        print(f"\n📈 Overall Metrics:")
        print(f"  • Total Queries: {report.total_queries}")
        print(f"  • Avg Retrieval Time: {report.avg_retrieval_time:.3f}s")
        print(f"  • Avg Relevance Score: {report.avg_relevance_score:.3f}")
        print(f"  • Overall Quality: {report.overall_quality.upper()}")
        
        print(f"\n🎯 Quality Distribution:")
        print(f"  • Excellent: {report.excellent_retrievals} ({report.excellent_retrievals/report.total_queries*100:.1f}%)")
        print(f"  • Good: {report.good_retrievals} ({report.good_retrievals/report.total_queries*100:.1f}%)")
        print(f"  • Fair: {report.fair_retrievals} ({report.fair_retrievals/report.total_queries*100:.1f}%)")
        print(f"  • Poor: {report.poor_retrievals} ({report.poor_retrievals/report.total_queries*100:.1f}%)")
        
        print(f"\n💡 Recommendations:")
        for i, rec in enumerate(report.recommendations, 1):
            print(f"  {i}. {rec}")
        
        print("\n" + "=" * 80)
    
    def export_report(self, report: EvaluationReport, filename: str = "evaluation_report.json"):
        """Export evaluation report to JSON file."""
        report_dict = {
            'summary': {
                'total_queries': report.total_queries,
                'avg_retrieval_time': report.avg_retrieval_time,
                'avg_relevance_score': report.avg_relevance_score,
                'overall_quality': report.overall_quality,
                'excellent_retrievals': report.excellent_retrievals,
                'good_retrievals': report.good_retrievals,
                'fair_retrievals': report.fair_retrievals,
                'poor_retrievals': report.poor_retrievals
            },
            'recommendations': report.recommendations,
            'query_metrics': [
                {
                    'query': m.query,
                    'num_results': m.num_results,
                    'avg_score': m.avg_score,
                    'retrieval_time': m.retrieval_time,
                    'avg_relevance': m.avg_relevance,
                    'context_quality': m.context_quality,
                    'missing_info': m.missing_info,
                    'redundancy_score': m.redundancy_score
                }
                for m in report.query_metrics
            ]
        }
        
        with open(filename, 'w') as f:
            json.dump(report_dict, f, indent=2)
        
        print(f"\n💾 Report exported to: {filename}")


# Predefined test query sets
MEDICAL_TEST_QUERIES = {
    "symptom_queries": [
        "What are the symptoms of influenza?",
        "What causes fever and headache?",
        "How do I know if I have a cold or flu?",
        "What are warning signs of pneumonia?",
        "When should I see a doctor for a cough?"
    ],
    "treatment_queries": [
        "How do I treat a common cold?",
        "What is the best treatment for flu?",
        "How to reduce fever naturally?",
        "What home remedies work for sore throat?",
        "Should I take antibiotics for cold?"
    ],
    "medication_queries": [
        "What are the side effects of ibuprofen?",
        "Can I take ibuprofen with other medications?",
        "What is the correct dosage of acetaminophen?",
        "Is ibuprofen safe during pregnancy?",
        "What pain reliever is best for children?"
    ],
    "prevention_queries": [
        "How can I prevent getting the flu?",
        "What are the best ways to boost immunity?",
        "Should I get a flu vaccine?",
        "How to prevent spreading cold to others?",
        "What vitamins help prevent illness?"
    ]
}
