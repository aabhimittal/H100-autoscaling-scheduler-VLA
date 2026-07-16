# Provisions the substrate the scheduler autoscales on: an EKS cluster with a
# small always-on CPU node group (gateway + Karpenter controller) and Karpenter
# wired to launch/terminate H100 (p5.48xlarge) nodes on demand. The H100 capacity
# itself is NOT a static node group — it is created just-in-time by the NodePool
# in deploy/k8s/10-h100-nodepool.yaml, which is the whole point of the scheduler.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws        = { source = "hashicorp/aws", version = "~> 5.40" }
    helm       = { source = "hashicorp/helm", version = "~> 2.12" }
    kubernetes = { source = "hashicorp/kubernetes", version = "~> 2.27" }
  }
}

provider "aws" {
  region = var.region
}

locals {
  tags = {
    Project                     = "h100-autoscaling-scheduler-vla"
    "karpenter.sh/discovery"    = var.cluster_name
  }
}

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.7"

  name = "${var.cluster_name}-vpc"
  cidr = "10.0.0.0/16"

  azs             = var.availability_zones
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24", "10.0.103.0/24"]

  enable_nat_gateway = true
  single_nat_gateway = true

  # Karpenter discovers subnets by this tag (see EC2NodeClass).
  private_subnet_tags = { "karpenter.sh/discovery" = var.cluster_name }
  tags                = local.tags
}

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.8"

  cluster_name    = var.cluster_name
  cluster_version = var.k8s_version

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  cluster_endpoint_public_access = true

  # Always-on CPU capacity for the control plane, gateway and Karpenter itself.
  eks_managed_node_groups = {
    system = {
      instance_types = ["m6i.large"]
      min_size       = 2
      max_size       = 4
      desired_size   = 2
    }
  }

  # Tag the cluster security group so Karpenter can discover it.
  node_security_group_tags = { "karpenter.sh/discovery" = var.cluster_name }
  tags                     = local.tags
}

# Karpenter controller: the component that actually turns unschedulable
# GPU-requesting Pods into H100 EC2 instances (and reclaims them when idle).
module "karpenter" {
  source  = "terraform-aws-modules/eks/aws//modules/karpenter"
  version = "~> 20.8"

  cluster_name          = module.eks.cluster_name
  enable_v1_permissions = true
  namespace             = "karpenter"

  node_iam_role_use_name_prefix   = false
  node_iam_role_name              = "KarpenterNodeRole-h100sched"
  create_pod_identity_association = true
  tags                            = local.tags
}

provider "helm" {
  kubernetes {
    host                   = module.eks.cluster_endpoint
    cluster_ca_certificate = base64decode(module.eks.cluster_certificate_authority_data)
    exec {
      api_version = "client.authentication.k8s.io/v1beta1"
      command     = "aws"
      args        = ["eks", "get-token", "--cluster-name", module.eks.cluster_name]
    }
  }
}

resource "helm_release" "karpenter" {
  namespace        = "karpenter"
  create_namespace = true
  name             = "karpenter"
  repository       = "oci://public.ecr.aws/karpenter"
  chart            = "karpenter"
  version          = var.karpenter_version

  set {
    name  = "settings.clusterName"
    value = module.eks.cluster_name
  }
  set {
    name  = "settings.interruptionQueue"
    value = module.karpenter.queue_name
  }
  set {
    name  = "serviceAccount.annotations.eks\\.amazonaws\\.com/role-arn"
    value = module.karpenter.iam_role_arn
  }
}

# The NVIDIA device plugin advertises nvidia.com/gpu on the H100 nodes so the
# scheduler's GPU requests become schedulable.
resource "helm_release" "nvidia_device_plugin" {
  namespace        = "kube-system"
  name             = "nvidia-device-plugin"
  repository       = "https://nvidia.github.io/k8s-device-plugin"
  chart            = "nvidia-device-plugin"
  version          = var.nvidia_device_plugin_version
  depends_on       = [module.eks]
}
