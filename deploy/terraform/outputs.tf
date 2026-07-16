output "cluster_name" {
  description = "EKS cluster name."
  value       = module.eks.cluster_name
}

output "cluster_endpoint" {
  description = "EKS API server endpoint."
  value       = module.eks.cluster_endpoint
}

output "configure_kubectl" {
  description = "Run this to point kubectl at the new cluster."
  value       = "aws eks update-kubeconfig --region ${var.region} --name ${module.eks.cluster_name}"
}

output "karpenter_node_role" {
  description = "IAM role Karpenter attaches to H100 nodes (referenced by EC2NodeClass)."
  value       = module.karpenter.node_iam_role_name
}

output "next_steps" {
  description = "Deploy the workload once the cluster is up."
  value       = "kubectl apply -k ../k8s"
}
